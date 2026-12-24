"""Disk-backed per-paper retrieval. Heavy imports stay inside the model path."""
import re
import threading
import os

lock = threading.RLock()
models = {}
timer = None
MODEL = "BAAI/bge-small-en-v1.5"


def release():
    with lock:
        if threading.current_thread() is timer:
            models.clear()


def model(kind):
    global timer
    if timer:
        timer.cancel()
    timer = threading.Timer(120, release)
    timer.daemon = True
    timer.start()
    if kind not in models:
        if kind == "dense":
            from fastembed import TextEmbedding
            models[kind] = TextEmbedding(MODEL)
        else:
            from fastembed.rerank.cross_encoder import TextCrossEncoder
            models[kind] = TextCrossEncoder("Xenova/ms-marco-MiniLM-L-6-v2")
    return models[kind]


def chunks(md):
    section = ""
    for block in re.split(r"(?m)(?=^#{1,6} )|\n\s*\n", md):
        if not block.strip():
            continue
        lines = block.strip().splitlines()
        if lines[0].startswith("#"):
            section = lines.pop(0)
        buf = []
        for line in lines + [""]:
            if not line.strip().startswith("|"):
                if buf:
                    yield section + "\n" + "\n".join(buf)
                    buf = []
                for i in range(0, len(line), 1400):
                    yield section + "\n" + line[i:i+1400]
            else:
                buf.append(line)
        if len(lines) == 0:
            yield section


def index(db, pid, md):
    parts = list(chunks(md))
    vectors = [None] * len(parts)
    if os.getenv("DENSE") == "1":
        with lock:
            vectors = [v.astype("float32").tobytes() for v in model("dense").embed(parts)]
    for part, vec in zip(parts, vectors, strict=True):
        key = db.execute("insert into ft(pid,body) values(?,?)", (pid, part)).lastrowid
        if vec:
            db.execute("insert into vectors values(?,?)", (key, vec))


def retrieve(db, ids, q, k=3):
    terms = " OR ".join('"' + w + '"' for w in re.findall(r"\w+", q)[:48])
    query = None
    result = {}
    for pid in ids:
        docs = dict(db.execute("select rowid,body from ft where pid=?", (pid,)))
        ranks = [[r[0] for r in db.execute(
            "select rowid from ft where ft match ? and pid=? order by rank limit 50",
            (terms, pid))] if terms else []]
        if os.getenv("DENSE") == "1":
            import numpy as np
            if query is None:
                with lock:
                    query = next(iter(model("dense").query_embed(q)))
            scores = [(float(np.frombuffer(v, dtype="float32") @ query), i)
                      for i, v in db.execute("select ft.rowid,v from vectors join ft on vectors.id=ft.rowid where ft.pid=?", (pid,))]
            ranks.append([i for _, i in sorted(scores, reverse=True)[:50]])
        weights = dict.fromkeys(docs, 0.)
        for ranking in ranks:
            for pos, i in enumerate(ranking):
                weights[i] += 1 / (60 + pos)
        candidates = [docs[i] for i in sorted(weights, key=weights.get, reverse=True)[:12]]
        if candidates and os.getenv("RERANK") == "1":
            with lock:
                scores = list(model("rank").rerank(q, candidates))
            candidates = [doc for _, doc in sorted(zip(scores, candidates), reverse=True)]
        result[pid] = "\n\n".join(candidates[:k])
    return result
