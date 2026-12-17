"""Admin-Only End-to-End Traceability Package for AWO."""

from awo.tracing.context import (
    TraceContext,
    current_trace_context,
    get_active_harness,
    set_active_harness,
    trace_scope,
)
from awo.tracing.keys import TRACE_KEY_CATALOG, TraceKey, detect_harness, phase_to_turn_key
from awo.tracing.recorder import (
    record_compiler_run,
    record_gate_and_improvement,
    record_jev_call,
    record_llm_call,
    record_mcp_turn,
    record_proxy_trace,
    record_trace,
    record_wave2_recompile,
)
from awo.tracing.store import AdminTraceStore

__all__ = [
    "AdminTraceStore",
    "TRACE_KEY_CATALOG",
    "TraceContext",
    "TraceKey",
    "current_trace_context",
    "detect_harness",
    "get_active_harness",
    "phase_to_turn_key",
    "record_compiler_run",
    "record_gate_and_improvement",
    "record_jev_call",
    "record_llm_call",
    "record_mcp_turn",
    "record_proxy_trace",
    "record_trace",
    "record_wave2_recompile",
    "set_active_harness",
    "trace_scope",
]
