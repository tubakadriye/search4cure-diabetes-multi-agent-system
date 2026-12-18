from __future__ import annotations

import json
from urllib.parse import urlsplit

from mcp import Client
from app.security.request_context import get_scope_assertion

_ALLOWED_MCP_HOSTS = {"mcp-article", "mcp-image", "mcp-tabular"}


async def call_mcp(url: str, tool_name: str, arguments: dict) -> str:
    parsed = urlsplit(url)
    if (parsed.scheme != "http" or parsed.hostname not in _ALLOWED_MCP_HOSTS
            or parsed.port not in {9001, 9002, 9003} or parsed.username or parsed.password
            or parsed.query or parsed.fragment or parsed.path != "/mcp"):
        raise ValueError("MCP endpoint is not an approved private service URL")
    # The opaque short-lived assertion was signed by the trusted Coordinator.
    # This agent forwards it; it has no signing secret and cannot change its claims.
    scoped_arguments = {**arguments, "scope_token": get_scope_assertion()}
    async with Client(url) as client:
        result = await client.call_tool(tool_name, scoped_arguments)
    if getattr(result, "structured_content", None) is not None:
        return json.dumps(result.structured_content, ensure_ascii=False, default=str)
    texts = [item.text for item in getattr(result, "content", []) if getattr(item, "text", None)]
    return "\n".join(texts) if texts else str(result)
