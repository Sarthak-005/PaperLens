"""Inspect PaperLens's RAG index (SQLite FTS5 chunks + optional dense vectors).

Usage (from the project folder):
  .venv\\Scripts\\python.exe rag_inspect.py papers
  .venv\\Scripts\\python.exe rag_inspect.py chunks <paper-id-prefix> [--limit N] [--full]
  .venv\\Scripts\\python.exe rag_inspect.py search "<question>" [<paper-id-prefix> ...] [--k 3]
  .venv\\Scripts\\python.exe rag_inspect.py export <paper-id-prefix> chunks.md
"""
import argparse
import os
import sqlite3
import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")
HOME = Path(os.getenv("PAPERLENS_HOME") or ROOT / "data")


def connect():
    db = HOME / "library.sqlite"
    if not db.exists():
        sys.exit(f"No database at {db}")
    return sqlite3.connect(db)


def resolve(c, prefix):
    rows = c.execute("select id,title from papers where id like ?", (prefix + "%",)).fetchall()
    if not rows:
        sys.exit(f"No paper id starts with {prefix!r}. Run: rag_inspect.py papers")
    if len(rows) > 1:
        sys.exit("Ambiguous prefix: " + ", ".join(r[0][:12] for r in rows))
    return rows[0]


def papers(c, _):
    print(f"{'id':14} {'chunks':>6} {'vectors':>7}  status / source / title")
    for pid, title, status, source in c.execute("select id,title,status,source from papers order by title"):
        n = c.execute("select count(*) from ft where pid=?", (pid,)).fetchone()[0]
        v = c.execute("select count(*) from vectors join ft on vectors.id=ft.rowid where ft.pid=?", (pid,)).fetchone()[0]
        print(f"{pid[:12]:14} {n:>6} {v:>7}  {status} / {source} / {title}")


def chunks(c, args):
    pid, title = resolve(c, args.paper)
    print(f"# {title}\n")
    rows = c.execute("select rowid,body from ft where pid=? order by rowid limit ?", (pid, args.limit))
    for rowid, body in rows:
        text = body if args.full else body[:300].replace("\n", " / ") + ("…" if len(body) > 300 else "")
        print(f"[{rowid}] ({len(body)} chars) {text}\n")


def search(c, args):
    from search import retrieve
    ids = [resolve(c, p)[0] for p in args.papers] or [r[0] for r in c.execute("select id from papers where status='Ready'")]
    print(f"Mode: {'hybrid (BM25 + dense)' if os.getenv('DENSE') == '1' else 'keyword (BM25)'}"
          f"{' + rerank' if os.getenv('RERANK') == '1' else ''}, top {args.k} per paper\n")
    titles = dict(c.execute("select id,title from papers"))
    for i, (pid, text) in enumerate(retrieve(c, ids, args.question, args.k).items(), 1):
        print(f"=== [P{i}] {titles.get(pid, pid)} ===\n{text or '(no matching chunks)'}\n")


def export(c, args):
    pid, title = resolve(c, args.paper)
    parts = [f"# {title}\n"] + [f"\n---\n**chunk {r} · {len(b)} chars**\n\n{b}\n"
                               for r, b in c.execute("select rowid,body from ft where pid=? order by rowid", (pid,))]
    Path(args.out).write_text("".join(parts), encoding="utf-8")
    print(f"Wrote {len(parts) - 1} chunks to {args.out}")


def main():
    p = argparse.ArgumentParser(description="Inspect PaperLens's RAG index")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("papers")
    s = sub.add_parser("chunks"); s.add_argument("paper"); s.add_argument("--limit", type=int, default=50); s.add_argument("--full", action="store_true")
    s = sub.add_parser("search"); s.add_argument("question"); s.add_argument("papers", nargs="*"); s.add_argument("--k", type=int, default=3)
    s = sub.add_parser("export"); s.add_argument("paper"); s.add_argument("out")
    args = p.parse_args()
    c = connect()
    try:
        {"papers": papers, "chunks": chunks, "search": search, "export": export}[args.cmd](c, args)
    finally:
        c.close()


if __name__ == "__main__":
    main()
