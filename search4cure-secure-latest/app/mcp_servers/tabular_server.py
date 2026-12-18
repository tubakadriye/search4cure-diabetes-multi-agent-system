from mcp.server import MCPServer
from app.db.session import verify_readonly_role
from app.config import MCP_TABULAR_TOKEN
from app.security.mcp_scope import verify_scope
from app.services.retrieval import search_tabular_records, get_dataset_schema
import json

mcp = MCPServer("Search4Cure Tabular Retrieval", instructions="Read-only structured dataset search with owner-scoped records")


@mcp.tool()
def search_table_records(query: str, dataset_id: str | None = None, limit: int = 5,
                         scope_token: str = "") -> str:
    """Search only records in datasets visible to the authenticated caller."""
    uid, is_admin = verify_scope(scope_token, MCP_TABULAR_TOKEN)
    return json.dumps(search_tabular_records(query, uid, is_admin, dataset_id, limit), ensure_ascii=False, default=str)


@mcp.tool()
def get_dataset_schema_tool(dataset_id: str | None = None, scope_token: str = "") -> str:
    """List only datasets and schemas visible to the authenticated caller."""
    uid, is_admin = verify_scope(scope_token, MCP_TABULAR_TOKEN)
    return json.dumps(get_dataset_schema(uid, is_admin, dataset_id), ensure_ascii=False, default=str)


if __name__ == "__main__":
    verify_readonly_role("search4cure_tabular_ro")
    mcp.run(transport="streamable-http", host="0.0.0.0", port=9003)
