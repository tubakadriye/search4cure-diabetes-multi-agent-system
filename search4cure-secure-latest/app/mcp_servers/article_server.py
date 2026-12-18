from mcp.server import MCPServer
from app.db.session import verify_readonly_role
from app.config import ENABLE_VISION_SUMMARY, MCP_ARTICLE_TOKEN
from app.security.mcp_scope import verify_scope
from app.services.retrieval import search_article_pages
from app.services.ollama import summarize_page_image
import json

mcp = MCPServer("Search4Cure Article Retrieval", instructions="Read-only article page semantic search")


@mcp.tool()
async def search_article_pages_tool(query: str, limit: int = 5, scope_token: str = "") -> str:
    """Search only the authenticated caller's indexed PDF pages using SBERT."""
    uid, is_admin = verify_scope(scope_token, MCP_ARTICLE_TOKEN)
    results = search_article_pages(query, uid, is_admin, limit)
    if ENABLE_VISION_SUMMARY:
        for item in results:
            if item.get("local_image_path"):
                try:
                    item["visual_summary"] = await summarize_page_image(item["local_image_path"], item["title"], item["page_number"])
                except Exception as exc:
                    item["visual_summary"] = f"Local vision summary unavailable: {type(exc).__name__}"
    for item in results:
        item.pop("local_image_path", None)
    return json.dumps(results, ensure_ascii=False)


if __name__ == "__main__":
    verify_readonly_role("search4cure_content_ro")
    mcp.run(transport="streamable-http", host="0.0.0.0", port=9001)
