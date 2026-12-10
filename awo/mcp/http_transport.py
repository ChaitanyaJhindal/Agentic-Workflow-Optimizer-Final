"""
Streamable HTTP JSON-RPC 2.0 Transport Adapter for AWO MCP Server (`/mcp`).
Lets remote coding agents (Antigravity, Cursor, Claude Code, Windsurf) call AWO tools
over HTTPS without installing Python locally.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from mcp.server.mcpserver import MCPServer

from awo.config import scrub_secrets
from awo.mcp.server import create_awo_mcp_server

_PROTOCOL_VERSION = "2025-03-26"


def _rpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": scrub_secrets(message)}}


async def handle_mcp_jsonrpc(
    payload: Dict[str, Any],
    server: Optional[MCPServer] = None,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Dispatch a single MCP JSON-RPC 2.0 request and return `(http_status, response_dict)`."""
    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
        return 400, _rpc_error(None, -32600, "Invalid JSON-RPC 2.0 request")

    method = str(payload.get("method") or "")
    req_id = payload.get("id")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}

    if method.startswith("notifications/") or req_id is None and method == "initialized":
        return 202, None

    srv = server or create_awo_mcp_server()
    if method == "initialize":
        return 200, _rpc_result(req_id, {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "awo-enterprise-optimizer", "version": "2.1.0"},
        })

    if method == "ping":
        return 200, _rpc_result(req_id, {})

    if method == "tools/list":
        tools = await srv.list_tools()
        return 200, _rpc_result(req_id, {
            "tools": [
                {
                    "name": t.name,
                    "description": t.description or "",
                    "inputSchema": t.input_schema,
                }
                for t in tools
            ]
        })

    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        if not name or not isinstance(args, dict):
            return 200, _rpc_error(req_id, -32602, "tools/call requires string 'name' and dict 'arguments'")
        try:
            call_res = await srv.call_tool(name, args)
            dumped = call_res.model_dump() if hasattr(call_res, "model_dump") else {}
            items = [
                {"type": "text", "text": str(c.get("text", ""))}
                for c in (dumped.get("content") or [])
                if isinstance(c, dict)
            ]
            return 200, _rpc_result(req_id, {
                "content": items,
                "isError": bool(dumped.get("is_error", False)),
            })
        except Exception as exc:
            return 200, _rpc_error(req_id, -32603, f"Tool '{name}' failed: {exc}")

    return 200, _rpc_error(req_id, -32601, f"Unsupported MCP method '{method}'")


def mcp_endpoint_info(public_url: str = "") -> Dict[str, Any]:
    """Return discovery metadata for GET /mcp health & integration inspection."""
    base = public_url.rstrip("/")
    return {
        "name": "awo-enterprise-optimizer",
        "version": "2.1.0",
        "transport": "streamable-http",
        "protocol_version": _PROTOCOL_VERSION,
        "endpoint": f"{base}/mcp" if base else "/mcp",
    }
