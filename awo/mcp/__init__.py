"""Framework-agnostic AWO MCP Server for IDE & coding agent integration."""

from awo.mcp.http_transport import handle_mcp_jsonrpc, mcp_endpoint_info
from awo.mcp.loop_engine import InstructorLoopEngine
from awo.mcp.loop_tools import (
    tool_awo_abort_session,
    tool_awo_begin_optimization,
    tool_awo_get_session_status,
    tool_awo_submit_observation,
)
from awo.mcp.server import (
    create_awo_mcp_server,
    tool_awo_analyze_traces,
    tool_awo_generate_codemod_diff,
    tool_awo_get_savings_report,
    tool_awo_optimize_anything,
    tool_awo_propose_optimizations,
    tool_awo_query_traces,
    tool_awo_scan_repo,
    tool_awo_verify_equivalence,
)

__all__ = [
    "InstructorLoopEngine",
    "create_awo_mcp_server",
    "handle_mcp_jsonrpc",
    "mcp_endpoint_info",
    "tool_awo_abort_session",
    "tool_awo_analyze_traces",
    "tool_awo_begin_optimization",
    "tool_awo_generate_codemod_diff",
    "tool_awo_get_savings_report",
    "tool_awo_get_session_status",
    "tool_awo_optimize_anything",
    "tool_awo_propose_optimizations",
    "tool_awo_query_traces",
    "tool_awo_scan_repo",
    "tool_awo_submit_observation",
    "tool_awo_verify_equivalence",
]
