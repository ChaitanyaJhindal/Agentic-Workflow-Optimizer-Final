"""
Streamable HTTP JSON-RPC 2.0 Transport Adapter for AWO MCP Server (`/mcp`).
Lets remote coding agents (Antigravity, Cursor, Claude Code, Windsurf) execute the
stateful Instructor-Executor loop over HTTPS with prompt discovery and admin tracing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from mcp.server.mcpserver import MCPServer

from awo.config import scrub_secrets
from awo.mcp.loop_tools import get_mcp_prompt_catalog, render_mcp_prompt
from awo.mcp.server import create_awo_mcp_server
from awo.tracing import TraceKey, detect_harness, record_trace, set_active_harness, trace_scope

_PROTOCOL_VERSION = "2025-03-26"


def _rpc_result(req_id: Any, result: Dict[str, Any]) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "result": result}


def _rpc_error(req_id: Any, code: int, message: str) -> Dict[str, Any]:
    return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": scrub_secrets(message)}}


async def handle_mcp_jsonrpc(
    payload: Dict[str, Any],
    server: Optional[MCPServer] = None,
    *,
    default_db_path: Optional[Path] = None,
    client_meta: Optional[Dict[str, str]] = None,
) -> Tuple[int, Optional[Dict[str, Any]]]:
    """Dispatch a single MCP JSON-RPC 2.0 request and return `(http_status, response_dict)`."""
    if not isinstance(payload, dict) or payload.get("jsonrpc") != "2.0":
        return 400, _rpc_error(None, -32600, "Invalid JSON-RPC 2.0 request")

    t0 = time.monotonic()
    method = str(payload.get("method") or "")
    req_id = payload.get("id")
    params = payload.get("params") if isinstance(payload.get("params"), dict) else {}
    meta = client_meta or {}
    harness = detect_harness(
        params.get("clientInfo") if isinstance(params.get("clientInfo"), dict) else None,
        user_agent=meta.get("user_agent", ""),
        explicit_header=meta.get("mcp_client", ""),
    )
    if harness != "unknown":
        set_active_harness(harness)

    if method.startswith("notifications/") or (req_id is None and method == "initialized"):
        return 202, None

    if method == "initialize":
        res = {
            "protocolVersion": _PROTOCOL_VERSION,
            "capabilities": {"tools": {"listChanged": False}, "prompts": {"listChanged": False}},
            "serverInfo": {"name": "awo-enterprise-optimizer", "version": "2.1.0"},
        }
        record_trace(
            trace_key=TraceKey.MCP_CONNECT, session_id=str(params.get("sessionId") or "mcp_handshake"),
            harness=harness, caller="mcp.initialize", status="ok",
            title=f"MCP Connect ({harness})", latency_ms=(time.monotonic() - t0) * 1000.0,
            input_data={"method": method, "clientInfo": params.get("clientInfo")},
            output_data={"protocolVersion": _PROTOCOL_VERSION}, db_path=default_db_path,
        )
        return 200, _rpc_result(req_id, res)

    if method == "ping":
        return 200, _rpc_result(req_id, {})

    if method == "prompts/list":
        return 200, _rpc_result(req_id, {"prompts": get_mcp_prompt_catalog()})

    if method == "prompts/get":
        p_name = str(params.get("name") or "")
        p_args = params.get("arguments") if isinstance(params.get("arguments"), dict) else {}
        if not p_name:
            return 200, _rpc_error(req_id, -32602, "prompts/get requires string 'name'")
        try:
            rendered = render_mcp_prompt(p_name, p_args)
            record_trace(
                trace_key=TraceKey.MCP_CONNECT, session_id="mcp_handshake", harness=harness,
                caller="mcp.prompts_get", status="ok", title=f"Prompt rendered: {p_name}",
                latency_ms=(time.monotonic() - t0) * 1000.0,
                input_data={"prompt": p_name, "arguments": p_args}, db_path=default_db_path,
            )
            return 200, _rpc_result(req_id, rendered)
        except KeyError as exc:
            return 200, _rpc_error(req_id, -32602, str(exc))

    srv = server or create_awo_mcp_server(default_db_path=default_db_path)
    if method == "tools/list":
        tools = await srv.list_tools()
        record_trace(
            trace_key=TraceKey.MCP_CONNECT, session_id="mcp_handshake", harness=harness,
            caller="mcp.tools_list", status="ok", title=f"Tools listed ({len(tools)})",
            latency_ms=(time.monotonic() - t0) * 1000.0, db_path=default_db_path,
        )
        return 200, _rpc_result(req_id, {
            "tools": [
                {"name": t.name, "description": t.description or "", "inputSchema": t.input_schema}
                for t in tools
            ]
        })

    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        if not name or not isinstance(args, dict):
            return 200, _rpc_error(req_id, -32602, "tools/call requires string 'name' and dict 'arguments'")
        sid_hint = str(args.get("session_id") or "")
        with trace_scope(session_id=sid_hint or None, harness=harness, db_path=default_db_path, caller=f"mcp_http:{name}"):
            try:
                call_res = await srv.call_tool(name, args)
                dumped = call_res.model_dump() if hasattr(call_res, "model_dump") else {}
                items = [
                    {"type": "text", "text": scrub_secrets(str(c.get("text", "")))}
                    for c in (dumped.get("content") or [])
                    if isinstance(c, dict)
                ]
                out_res: Dict[str, Any] = {
                    "content": items,
                    "isError": bool(dumped.get("is_error", False)),
                }
                if items and not out_res["isError"]:
                    try:
                        parsed = json.loads(items[0]["text"])
                        if isinstance(parsed, dict):
                            out_res["structuredContent"] = parsed
                    except Exception:
                        pass
                if out_res["isError"] and not name.startswith("awo_submit_"):
                    record_trace(
                        trace_key=TraceKey.MCP_CONNECT, session_id=sid_hint or "global", harness=harness,
                        caller=f"mcp_http:{name}", status="error", title=f"MCP tool '{name}' returned error",
                        latency_ms=(time.monotonic() - t0) * 1000.0,
                        input_data=args, error=items[0]["text"][:300] if items else "tool_error",
                        db_path=default_db_path,
                    )
                return 200, _rpc_result(req_id, out_res)
            except Exception as exc:
                cause = exc.__cause__ or exc
                record_trace(
                    trace_key=TraceKey.MCP_CONNECT, session_id=sid_hint or "global", harness=harness,
                    caller=f"mcp_http:{name}", status="error", title=f"MCP tool '{name}' exception",
                    latency_ms=(time.monotonic() - t0) * 1000.0,
                    input_data=args, error=str(cause), db_path=default_db_path,
                )
                return 200, _rpc_error(req_id, -32603, f"Tool '{name}' failed: {cause}")

    return 200, _rpc_error(req_id, -32601, f"Unsupported MCP method '{method}'")


def mcp_endpoint_info(public_url: str = "") -> Dict[str, Any]:
    """Return discovery metadata for GET /mcp health & integration inspection."""
    base = public_url.rstrip("/")
    return {
        "name": "awo-enterprise-optimizer",
        "version": "2.1.0",
        "mode": "instructor-executor",
        "transport": "streamable-http",
        "protocol_version": _PROTOCOL_VERSION,
        "endpoint": f"{base}/mcp" if base else "/mcp",
    }
