import os
import subprocess
import unittest
import httpx
from unittest.mock import patch
import analysis_engine as engine


@patch.dict(os.environ, OPENROUTER_API_KEY="test", MODEL="test-model", LOCAL_MODEL_PATH="", LLM_PROVIDERS="codex,openrouter,local")
@patch.object(engine, "codex_path", return_value="codex.exe")
class Providers(unittest.TestCase):
    def test_codex_first(self, path):
        with patch.object(engine, "codex_reply", return_value="answer"), patch.object(engine, "http_complete") as http:
            name, parts = engine.complete("CHAT", "system", "question")
            self.assertEqual((name, "".join(parts)), ("Codex CLI", "answer"))
            http.assert_not_called()

    def test_timeout(self, path):
        with patch.object(engine, "codex_reply", side_effect=subprocess.TimeoutExpired("codex", 1)), \
                patch.object(engine, "http_complete", return_value=["fallback"]) as http:
            name, parts = engine.complete("CHAT", "system", "question")
            self.assertEqual((name, "".join(parts)), ("OpenRouter", "fallback"))
            http.assert_called_once_with("OpenRouter", "CHAT", "system", "question")

    def test_invalid_report(self, path):
        def run(args, **kwargs):
            engine.Path(args[args.index("--output-last-message") + 1]).write_text("{}")
            self.assertIn("--output-schema", args)
            self.assertNotIn("paper content", args)
            self.assertNotIn("OPENROUTER_API_KEY", kwargs["env"])

        report = engine.Report(**dict.fromkeys(engine.Report.model_fields, "example"))
        with patch.object(subprocess, "run", run), patch.object(engine, "http_complete", return_value=[report.model_dump_json()]):
            self.assertEqual(engine.analyze("title", "paper content", []), ("OpenRouter", report))

    def test_no_cli(self, path):
        path.return_value = None
        self.assertEqual(engine.provider(), "OpenRouter")

    def test_offline_when_both_missing(self, path):
        path.return_value = None
        with patch.dict(os.environ, OPENROUTER_API_KEY=""):
            self.assertIsNone(engine.provider())

    def test_missing_fallback(self, path):
        with patch.dict(os.environ, OPENROUTER_API_KEY=""), patch.object(engine, "codex_reply", side_effect=OSError):
            with self.assertRaisesRegex(RuntimeError, "OpenRouter is not configured"):
                engine.complete("CHAT", "system", "question")

    def test_openrouter_role_only_event_does_not_prevent_fallback(self, path):
        events = (
            'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
            'data: {"error":{"message":"upstream unavailable"}}\n\n'
        )
        transport = httpx.MockTransport(lambda request: httpx.Response(200, text=events))
        with httpx.Client(transport=transport) as client, tempfile_model() as folder, \
                patch.dict(os.environ, LLM_PROVIDERS="openrouter,local", LOCAL_MODEL_PATH=folder), \
                patch.object(engine.httpx, "stream", side_effect=client.stream), \
                patch.object(engine.local_llm, "generate", return_value=iter(["local answer"])):
            name, parts = engine.complete("CHAT", "system", "question")
            self.assertTrue(name.startswith("Local model"))
            self.assertEqual("".join(parts), "local answer")

    def test_docling_default_parser(self, path):
        import sys
        from types import SimpleNamespace
        fake_doc = SimpleNamespace(tables=[], export_to_markdown=lambda: "# Docling MD")
        fake_conv = SimpleNamespace(convert=lambda _: SimpleNamespace(document=fake_doc))
        fake_mod = SimpleNamespace(DocumentConverter=lambda: fake_conv)
        with patch.dict(sys.modules, {"docling.document_converter": fake_mod}):
            with patch.dict(os.environ, {}, clear=False):
                os.environ.pop("PARSER", None)
                self.assertEqual(engine.parse("dummy.pdf"), ("# Docling MD", []))
            with patch.dict(os.environ, PARSER=""):
                self.assertEqual(engine.parse("dummy.pdf"), ("# Docling MD", []))

    def test_remote_docling(self, path):
        import tempfile, httpx
        calls = []

        def handler(request):
            calls.append((request.method, request.url.path, request.headers.get("x-api-key")))
            if request.url.path.endswith("/async"):
                return httpx.Response(200, json={"task_id": "t1", "task_status": "pending"})
            if "/status/poll/" in request.url.path:
                return httpx.Response(200, json={"task_id": "t1", "task_status": "success"})
            return httpx.Response(200, json={"status": "success", "document": {"md_content": "# Remote MD"}})

        real = httpx.Client
        with tempfile.TemporaryDirectory() as folder:
            pdf = engine.Path(folder) / "paper.pdf"
            pdf.write_bytes(b"%PDF-1.4")
            with patch.dict(os.environ, PARSER="docling", DOCLING_URL="https://docling.example/", DOCLING_API_KEY="k"), \
                    patch.object(engine.httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw)):
                self.assertEqual(engine.parse(pdf), ("# Remote MD", []))
        self.assertEqual([c[1] for c in calls], ["/v1/convert/file/async", "/v1/status/poll/t1", "/v1/result/t1"])
        self.assertTrue(all(c[2] == "k" for c in calls))

    def test_pymupdf_parser(self, path):
        import tempfile
        from reportlab.pdfgen.canvas import Canvas
        with tempfile.TemporaryDirectory() as folder:
            pdf = engine.Path(folder) / "paper.pdf"
            canvas = Canvas(str(pdf))
            canvas.drawString(80, 730, "Fast parsing with PyMuPDF")
            canvas.save()
            with patch.dict(os.environ, PARSER="pymupdf"):
                md, tables = engine.parse(pdf)
        self.assertIn("Fast parsing", md)
        self.assertIsInstance(tables, list)

    def test_unknown_parser(self, path):
        with patch.dict(os.environ, PARSER="nope"):
            with self.assertRaisesRegex(ValueError, "Unknown PARSER"):
                engine.parse("dummy.pdf")

    def test_local_fallback(self, path):
        with tempfile_model() as folder, patch.dict(os.environ, LOCAL_MODEL_PATH=folder, OPENROUTER_API_KEY=""), \
                patch.object(engine, "codex_reply", side_effect=OSError), \
                patch.object(engine.local_llm, "generate", return_value=iter(["local ", "answer"])):
            name, parts = engine.complete("CHAT", "system", "question")
            self.assertTrue(name.startswith("Local model"))
            self.assertEqual("".join(parts), "local answer")

    def test_provider_order(self, path):
        with tempfile_model() as folder, patch.dict(os.environ, LOCAL_MODEL_PATH=folder, LLM_PROVIDERS="local,openrouter"):
            self.assertTrue(engine.provider().startswith("Local model"))
            with patch.object(engine.local_llm, "generate", side_effect=RuntimeError("boom")), \
                    patch.object(engine, "http_complete", return_value=["remote"]):
                self.assertEqual(engine.complete("CHAT", "s", "q")[0], "OpenRouter")

    def test_lenient_local_report(self, path):
        raw = '```json\n{"title": "T", "results": ["a", "b"], "extra": 1}\n```'
        report = engine.Report.model_validate_json(engine.lenient_report(raw))
        self.assertEqual(report.title, "T")
        self.assertEqual(report.results, "- a\n- b")
        self.assertEqual(report.topic, "Inbox")
        nested = engine.Report.model_validate_json(engine.lenient_report('{"results": {"accuracy": 65.4, "notes": ["x"]}}'))
        self.assertEqual(nested.results, "**Accuracy:** 65.4\n**Notes:** \n- x")

    def test_hardware_quantization_policy(self, path):
        from types import SimpleNamespace
        llm = engine.local_llm
        with tempfile_model() as folder, patch.object(llm, "has_bitsandbytes", return_value=True):
            with patch.dict(os.environ, LOCAL_QUANTIZATION="auto", LOCAL_MAX_CHARS="auto", LOCAL_DEVICE="cpu"):
                self.assertEqual(llm.resolve_quantization("cpu", folder), ("4bit", False))
                self.assertEqual(llm.max_chars(), 24000)
            big_gpu = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(total_memory=24 * 1024**3)))
            small_gpu = SimpleNamespace(cuda=SimpleNamespace(get_device_properties=lambda _: SimpleNamespace(total_memory=6 * 1024**3)))
            (engine.Path(folder) / "model.safetensors").write_bytes(b"x" * 10)
            with patch.object(llm, "weight_bytes", return_value=7 * 1024**3), \
                    patch.dict(os.environ, LOCAL_QUANTIZATION="auto", LOCAL_MAX_CHARS="auto", LOCAL_DEVICE="cuda"):
                self.assertEqual(llm.resolve_quantization("cuda", folder, big_gpu), ("none", False))
                self.assertEqual(llm.resolve_quantization("cuda", folder, small_gpu), ("4bit", False))
                self.assertEqual(llm.max_chars(), 120000)
            (engine.Path(folder) / "config.json").write_text('{"quantization_config": {"quant_method": "awq"}}')
            self.assertEqual(llm.resolve_quantization("cuda", folder, small_gpu), ("prequantized", False))


from contextlib import contextmanager


@contextmanager
def tempfile_model():
    import tempfile
    with tempfile.TemporaryDirectory() as folder:
        (engine.Path(folder) / "config.json").write_text("{}")
        yield folder
