import os
import json
import unittest
import tempfile
import time
from io import BytesIO
from pathlib import Path
from fastapi.testclient import TestClient
from reportlab.pdfgen.canvas import Canvas
from unittest.mock import patch
import app
from search import chunks


class Workbench(unittest.TestCase):
    def test_hybrid(self):
        import numpy as np
        import sqlite3
        import search
        class FakeEncoder:
            def embed(self, parts):
                return [np.array([1.,0.] if "semantic" in s else [0.,1.]) for s in parts]
            def query_embed(self, text):
                yield np.array([1.,0.])
        c = sqlite3.connect(":memory:")
        try:
            c.executescript("create virtual table ft using fts5(pid unindexed,body);"
                            "create table vectors(id integer primary key,v blob);")
            with patch.dict(os.environ,DENSE="1",RERANK="0"), patch.object(search,"model",return_value=FakeEncoder()):
                for pid in ["A","B"]:
                    search.index(c,pid,"noise\n\nsemantic "+pid+"\n\nkeyword "+pid)
                results = search.retrieve(c,["A","B"],"keyword",2)
                for pid in ["A","B"]:
                    self.assertIn("semantic "+pid,results[pid])
                    self.assertIn("keyword "+pid,results[pid])
        finally:
            c.close()

    def test_table(self):
        table = "| a | b |\n|---|---|\n" + "| 1 | 2 |\n"*700
        self.assertIn("## Test\n"+table.strip(), list(chunks("## Test\n\n"+table)))

    def test_flow(self):
        env = dict(CODEX_ENABLED="0",OPENROUTER_API_KEY="",LOCAL_MODEL_PATH="",DENSE="0",RERANK="0",PARSER="basic")
        with tempfile.TemporaryDirectory() as folder, patch.object(app,"HOME",Path(folder)), \
                patch.dict(os.environ,env), TestClient(app.app) as client:
            self.assertEqual(client.post("/api/examples").status_code,403)
            client.headers.update({"x-paperlens":"1"})
            self.assertEqual(client.get("/").status_code,200)
            client.post("/api/examples").raise_for_status()
            client.post("/api/examples").raise_for_status()
            papers = client.get("/api/library").json()["papers"]
            self.assertEqual(len(papers),3)
            ids = [p["id"] for p in papers]
            for q,scope,mode in [("compare methods",ids,"Summary"),("recall",ids,"Evidence"),("details",ids[:1],"Full")]:
                body = dict(q=q,ids=scope)
                result = client.post("/api/chat",json=body).raise_for_status()
                events = [json.loads(s[6:]) for s in result.text.strip().split("\n\n")]
                self.assertEqual(events[0]["mode"],mode)
                tid = events[-1]["tid"]
                record = client.get("/api/threads/"+tid).json()
                self.assertEqual(record["ids"],scope)
                self.assertIn("[P"+str(len(scope))+"]",record["messages"][0]["answer"])
                self.assertEqual(client.post("/api/chat",json=dict(body,tid=tid,ids=ids[1:])).status_code,409)
            for path in ["paper/"+ids[0],"thread/"+tid]:
                for ext,magic in [("pdf",b"%PDF"),("docx",b"PK"),("md",b"#")]:
                    r = client.get("/api/export/"+path+"/"+ext).raise_for_status()
                    self.assertTrue(r.content.startswith(magic))
            buf = BytesIO()
            pdf = Canvas(buf)
            pdf.drawString(80,730,"Tiny paper about language models")
            pdf.save()
            files = {"file":("tiny.pdf",buf.getvalue(),"application/pdf")}
            pid = client.post("/api/upload",files=files).raise_for_status().json()["id"]
            self.assertTrue(client.post("/api/upload",files=files).json()["duplicate"])
            for _ in range(150):
                row = client.get("/api/papers/"+pid).json()
                if row["status"]!="Processing":
                    break
                time.sleep(.1)
            self.assertEqual(row["status"],"Ready")
            self.assertIn("Tiny paper",row["md"])


if __name__ == "__main__":
    unittest.main()
