# PaperLens Research Workbench

PaperLens is a single-user workbench for reading and comparing research papers. Import PDFs to extract text and tables, generate a structured report, and ask questions across selected papers. PaperLens keeps your library and conversations in local SQLite and exports both reports and chats as Markdown, DOCX, or PDF.

PaperLens uses **retrieval-augmented generation (RAG)** in **Evidence** chat mode: it finds relevant passages from the selected papers and gives those passages to the model to answer your question. Keyword retrieval works by default; semantic vector search and reranking are optional.

## Screenshots

**After processing a PDF.** The Analysis tab shows the structured report. Switch to Tables or Source to inspect the extracted content.

![PaperLens Analysis tab showing the HiPRAG report and 10 detected tables](./docs/screenshots/paper-analysis.png)

**After asking a question.** Evidence mode retrieves passages from the selected paper. The assistant's answer and its paper reference are saved under Conversations.

![PaperLens Evidence chat answering a question about HiPRAG with a P1 paper reference](./docs/screenshots/evidence-chat.png)

Both screenshots use the HiPRAG paper and OpenRouter. PaperLens parsed the PDF with PyMuPDF, and the chat uses Evidence mode with keyword retrieval.

## Architecture

```mermaid
flowchart TD
    UI[React workbench in browser or VS Code] <--> API[Local FastAPI]
    API -->|Import PDF| Parser[Docling, PyMuPDF or pypdf]
    Parser -->|Text and tables| Analyze[Build structured report]
    Parser -->|Text chunks| Index[Build FTS5 index and optional vectors]
    Analyze -->|Save report and source| DB[(Local SQLite library)]
    Index --> DB
    API -->|Evidence question and selected papers| RAG[Retrieve per paper and optionally rerank]
    DB -->|Indexed passages| RAG
    RAG -->|Relevant excerpts| Answer[Generate answer and save conversation]
    API -->|Summary or Full context| Answer
    Analyze <--> Model[Codex CLI, OpenRouter or local model]
    Answer <--> Model
    Answer --> DB
    Answer -->|Stream answer| API
    DB -->|Reports and conversations| Exports[Markdown, DOCX or PDF exports]
```

The extension wraps the same React app in a webview and adds a native paper tree, PDF picker, status bar, and log channel. It does not host an inference model or start the API. Both clients use the same data and provider settings.

[app.py](./app.py) validates and deduplicates uploads by content hash, queues parsing and analysis, persists reports, and streams chat events. [analysis_engine.py](./analysis_engine.py) handles PDF parsing and provider routing; [local_llm.py](./local_llm.py) runs on-device inference. [search.py](./search.py) indexes extracted text and retrieves evidence per paper. [formats.py](./formats.py) handles exports. [mcp_server.py](./mcp_server.py) is an optional read-only stdio bridge; install `mcp` separately and start the API first.

## Set up on Windows

1. Install Python 3.12. Install VS Code 1.96+ if you want the extension and Node.js 22 or 24 if you want to rebuild the UI.
2. Open PowerShell in the repo. Create an environment and copy the config template **only if you do not already have a config**:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```

3. Pick one provider below. For a quick first import, set `PARSER=pymupdf` for layout-aware text and tables, or `PARSER=basic` for text-only extraction without model downloads.
4. Start the API and leave this terminal open:

   ```powershell
   .\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 8765
   ```

5. Open [http://127.0.0.1:8765](http://127.0.0.1:8765), or follow the VS Code steps below. Restart the backend after editing `.env`; inherited environment variables override file values.

On macOS/Linux, use `python3.12 -m venv .venv` and `.venv/bin/python` in place of the Windows commands. On Windows, [Start-PaperLens.cmd](./Start-PaperLens.cmd) is an alternative launcher that initializes an environment using Python on PATH, starts the API, and opens the extension host if `code.cmd` is available.

### VS Code extension with Codex CLI

1. Install the Codex CLI, run `codex login`, and confirm `codex login status` under the account that starts PaperLens. The PaperLens extension is a client, not the OpenAI extension.
2. Set `LLM_PROVIDERS=codex`, `CODEX_ENABLED=1`, and `CODEX_PATH=auto` in `.env`. If the CLI is not discovered, set `CODEX_PATH` to the full native executable path. `CODEX_MODEL=default` uses the CLI default; `CODEX_TIMEOUT` limits each request.
3. Start the API on port 8765. Open the repo in VS Code, press **F5**, and select **PaperLens extension**. Alternatively, from the repo run `code --new-window --extensionDevelopmentPath "$PWD/extension" "$PWD"`.
4. In the **Extension Development Host**, run **PaperLens: Open workbench**. Use **PaperLens: Import PDFs**, then **PaperLens: Refresh library** in Explorer if needed. Select a ready paper to open it. **PaperLens: Show logs** opens the extension's output channel.
5. In the workbench, confirm the paper lists **Codex CLI** as its source and use **Ask this paper**. For a live provider check, import a new PDF or reanalyze an existing PDF instead of relying on the precomputed demo reports.

The VS Code extension also works with OpenRouter, a local model or offline excerpts: change the backend config, not the extension.

### OpenRouter

1. Create an OpenRouter API key and choose an exact model ID from [the model catalog](https://openrouter.ai/models). Choose a model that supports JSON mode for paper analysis.
2. Set these values in `.env`, replacing the placeholders:

   ```dotenv
   LLM_PROVIDERS=openrouter
   OPENROUTER_API_KEY=your-key
   MODEL=provider/model-id
   ```

3. Restart PaperLens. Import a PDF and check that the ready report lists **OpenRouter**. Ask a question and verify the answer saves to **Conversations**.

`ANALYSIS_MODEL` and `CHAT_MODEL` override `MODEL` per task; `FALLBACK_MODEL` adds a backup model within OpenRouter. `MAX_TOKENS` caps output and can affect credit reservation; too low a cap can cut off a report. Requests send the selected text and chat context to the service and may incur charges.

### Local Hugging Face model

1. Install the optional runtime and download an instruction-tuned model with a chat template, or point PaperLens at an existing model directory. For example:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r models.txt
   .\.venv\Scripts\python.exe download_model.py Qwen/Qwen2.5-1.5B-Instruct --dir .\data\models --set-env
   ```

2. Check that `LOCAL_MODEL_PATH` points to the downloaded directory containing `config.json`, tokenizer files and weights. Set:

   ```dotenv
   LLM_PROVIDERS=local
   LOCAL_DEVICE=auto
   LOCAL_QUANTIZATION=none
   ```

3. Restart PaperLens. Import a short PDF and ask a question. The first request loads the weights; the paper source should say **Local model**. Start with a small model if running on CPU.

`LOCAL_DEVICE=auto` selects CUDA, XPU, MPS or CPU. `none` is the recommended starting point; `auto`, `4bit` and `8bit` depend on the hardware and compatible bitsandbytes builds. `LOCAL_MAX_CHARS` and `LOCAL_MAX_TOKENS` bound model input and output, `LOCAL_TIMEOUT` controls the wait for streamer output, and `LOCAL_IDLE_SECONDS` controls when idle weights are released. Model downloads require network access; completed weights can run locally. Leave `DOCLING_URL` blank to avoid sending PDFs to a remote parser.

### Offline or fallback operation

Set `LLM_PROVIDERS=` for offline excerpts: you can import, inspect, retrieve and export text without generated answers. To enable failover, list providers in priority order (for example, `LLM_PROVIDERS=codex,openrouter,local`). PaperLens skips unconfigured providers and tries the next provider when analysis fails or chat fails before text starts streaming. A failure mid-answer does not silently restart on another provider. The header shows the first configured provider, while a paper's source shows which provider produced that report.

## Configure retrieval and parsing

Edit `.env` using [.env.example](./.env.example) as a reference. Restart the backend after changes; shell environment variables take precedence. The **provider** controls who generates the report and answer, the **parser** controls PDF extraction, and the **retrieval** settings control which passages enter an Evidence answer. You can mix these independently.

| If you want to… | Set in `.env` | Then… |
| --- | --- | --- |
| Start with lightweight keyword RAG | `DENSE=0`, `RERANK=0` (defaults) | Select **Evidence** in chat. SQLite FTS5 matches terms in the selected papers without an embedding download. |
| Find passages that use different wording | `DENSE=1`, `RERANK=0` | Install FastEmbed, then reanalyze previously imported PDFs to add vectors. Evidence combines keyword and semantic results rather than replacing keyword search. |
| Improve passage ordering without vectors | `DENSE=0`, `RERANK=1` | Install FastEmbed. The reranker scores the keyword candidates against the question. No reindexing is needed. |
| Use both semantic search and reranking | `DENSE=1`, `RERANK=1` | Install FastEmbed and reanalyze existing PDFs. This uses more compute at indexing time and adds latency to Evidence questions. |
| Extract text quickly from a text-based PDF | `PARSER=basic` | No OCR or table extraction. Use `PARSER=pymupdf` if you also want Markdown structure and table detection. |
| Extract complex layouts or try OCR on scans | `PARSER=docling` with `DOCLING_URL=`, or `PARSER=pymupdf` with `PYMUPDF_LAYOUT=1` and `PYMUPDF_OCR=1` | Reanalyze PDFs imported under previous parser settings. OCR is slower; check the Source tab for extraction errors. |
| Keep both PDFs and inference local | `LLM_PROVIDERS=local`, set `LOCAL_MODEL_PATH`, and leave `DOCLING_URL=` | Follow the local model setup above. Use `LLM_PROVIDERS=` instead if you only want extracted passages, with no generated answer. |

For vector search or reranking, install the optional retrieval dependency if it is not already installed (it is also included in [models.txt](./models.txt)):

```powershell
.\.venv\Scripts\python.exe -m pip install "fastembed>=0.6,<1"
```

The embedding and reranking models download on first use and then run locally. With dense search enabled, the first new import or reanalysis builds vectors; existing keyword-only entries remain searchable by keyword until reanalyzed. **Evidence** fetches up to three passages per selected paper, then the model answers from those passages with paper-level references such as `[P1]`. **Summary** and **Full** pass report text or extracted source directly and do not use these retrieval settings.

## Workbench options

| Option | What it does |
| --- | --- |
| **Import PDFs** / **Load three fictional studies** | Queue one or more PDFs (100 MB each), or seed an empty library with precomputed examples. |
| **Find a paper** | Filter the library by title or topic. |
| **Analysis / Tables / Source** | Read the structured report, inspect extracted tables, or see the parsed Markdown. |
| **Re-analyze** | Reprocess a stored PDF with the current settings; fictional studies have no original PDF. |
| **Ask this paper / New chat** | Ask about one paper or select several with the library checkboxes. No selection means all ready papers. Changing scope starts a new conversation. |
| **Conversations** | Resume saved questions and answers without changing their paper scope. |
| **MD / DOCX / PDF** | Download the current report or conversation. |

| Chat mode | Context sent to the model |
| --- | --- |
| **Auto** | Picks Summary for broad comparisons, Full for up to two small papers, or Evidence otherwise. |
| **Summary** | Uses report sections; useful for comparing methods or findings. |
| **Full** | Uses converted source Markdown; large scopes can exceed the input cap. |
| **Evidence** | Retrieves matching excerpts separately from each selected paper, useful for targeted questions. |

| Backend setting | Options |
| --- | --- |
| `PARSER` | `docling` (default, richer layout and table extraction), `pymupdf` (faster Markdown and tables), `basic` (text only, no OCR). |
| `PYMUPDF_LAYOUT` / `PYMUPDF_OCR` | Set layout to `1` for enhanced recognition; OCR applies only with layout enabled. |
| `DOCLING_URL` | Optional Docling Serve URL. With `PARSER=docling`, sends the original PDF for remote conversion. See [.env.example](./.env.example) for API key, OCR and timeout settings. |
| `PAPERLENS_HOME` | Override the directory holding uploaded PDFs and SQLite. Defaults to `data/` in the repo. |

## Build and verify

The built UI in [extension/ui/](./extension/ui/) is already included. Rebuild after editing the frontend:

```powershell
npm.cmd ci
npm.cmd run build
.\.venv\Scripts\python.exe -m unittest -v
node --check extension/extension.cjs
```

Automated tests cover provider selection/fallback, parsing, retrieval, PDF upload, saved chat and exports. For a live smoke test, select one provider at a time, import a small text PDF, wait for **Ready**, confirm **Source** and **Analysis**, ask a question in **Evidence** mode, reopen the saved chat, and download an export. In VS Code, also check that opening a paper from the Explorer selects that paper in the webview. A configured provider indicator alone does not verify credentials, model compatibility or connectivity.

Keep the API on loopback: PaperLens has no multi-user authentication. Keep `.env` out of Git, and back up the data directory with the server stopped. Hosted providers receive selected paper text; remote Docling receives the original file. Verify generated claims against the source.

## API and limits

The running backend exposes [interactive API docs](http://127.0.0.1:8765/docs). The workbench reads `/api/library` and `/api/runtime`, queues work at `/api/upload` and `/api/papers/{id}/reanalyze`, receives chat events from `/api/chat`, and downloads exports from `/api/export/{kind}/{id}/{format}`. POST requests must include `X-PaperLens: 1`; this header is not authentication.

Ingestion processes one paper at a time. Scans need OCR, and complex layouts, equations, or tables may not extract or export cleanly. Long papers or wide chat scopes can exceed model context limits; try **Evidence** or a smaller scope.

PaperLens is MIT licensed; see [LICENSE](./LICENSE) and [third-party notices](./THIRD_PARTY.txt).
