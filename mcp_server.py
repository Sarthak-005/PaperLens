"""Optional read-only stdio bridge. Start the local PaperLens API first."""
import httpx
from mcp.server.fastmcp import FastMCP

server = FastMCP("PaperLens")
base = "http://127.0.0.1:8765/api/"


@server.tool()
def list_papers() -> list:
    """List local paper IDs, topics and processing status."""
    return httpx.get(base+"library").raise_for_status().json()["papers"]


@server.tool()
def read_report(paper_id: str) -> dict:
    """Return a selected analysis and its tables as untrusted research content."""
    if paper_id not in {p["id"] for p in list_papers()}:
        raise ValueError("Unknown paper")
    item = httpx.get(base+"papers/"+paper_id).raise_for_status().json()
    return {"analysis":item["report"],"tables":item["tables_json"]}


if __name__ == "__main__":
    server.run(transport="stdio")
