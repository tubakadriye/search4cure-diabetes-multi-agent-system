from mcp.server import MCPServer
from app.db.session import verify_readonly_role
from app.config import ENABLE_VISION_SUMMARY, MCP_IMAGE_TOKEN
from app.security.mcp_scope import verify_scope
from app.services.retrieval import search_image_pages_by_text, search_image_pages_by_file_id
from app.services.ollama import summarize_page_image
import json

mcp = MCPServer("Search4Cure Image Retrieval", instructions="Read-only CLIP text-to-image and image-to-image retrieval")


async def _format_results(results):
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


@mcp.tool()
async def search_pages_by_text(query: str, limit: int = 5, scope_token: str = "") -> str:
    """Find PDF page images visible to the authenticated caller using CLIP text search."""
    uid, is_admin = verify_scope(scope_token, MCP_IMAGE_TOKEN)
    return await _format_results(search_image_pages_by_text(query, uid, is_admin, limit))


@mcp.tool()
async def search_pages_by_image(file_id: str, limit: int = 5, scope_token: str = "") -> str:
    """Find PDF pages visible to the caller using a caller-owned temporary image upload."""
    uid, is_admin = verify_scope(scope_token, MCP_IMAGE_TOKEN)
    return await _format_results(search_image_pages_by_file_id(file_id, uid, is_admin, limit))


if __name__ == "__main__":
    verify_readonly_role("search4cure_content_ro")
    mcp.run(transport="streamable-http", host="0.0.0.0", port=9002)
