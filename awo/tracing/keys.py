"""
Simple, self-explanatory trace keys and agent harness detection for AWO Admin Tracing.
"""

from __future__ import annotations

from typing import Any, Dict, Optional


class TraceKey:
    """Canonical dotted trace keys covering every traceable layer in AWO."""

    MCP_CONNECT = "mcp.connect"
    MCP_SESSION_START = "mcp.session.start"
    MCP_TURN_DISCOVERY = "mcp.turn.discovery"
    MCP_TURN_TELEMETRY = "mcp.turn.telemetry"
    MCP_TURN_TARGETED_FETCH = "mcp.turn.targeted_fetch"
    MCP_TURN_WAVE_APPLY = "mcp.turn.wave_apply"
    MCP_TURN_REMEDIATE = "mcp.turn.remediate"
    MCP_TURN_VERIFY = "mcp.turn.verify"
    MCP_TURN_STATUS = "mcp.turn.status"
    MCP_REITERATE_REMEDIATE = "mcp.reiterate.remediate"
    MCP_REITERATE_WAVE2_RECOMPILE = "mcp.reiterate.wave2_recompile"
    MCP_SESSION_COMPLETE = "mcp.session.complete"
    MCP_SESSION_ABORT = "mcp.session.abort"
    MCP_LEGACY_TOOL = "mcp.legacy_tool"

    LLM_GEMINI_CALL = "llm.gemini.call"
    LLM_OPENROUTER_CALL = "llm.openrouter.call"
    LLM_GROQ_CALL = "llm.groq.call"
    LLM_JEV_CLASSIFY = "llm.jev.classify"

    COMPILER_COMPILE = "compiler.compile"
    COMPILER_TIER1_CANONICALIZE = "compiler.tier1.canonicalize"
    COMPILER_TIER2_TOPOLOGY = "compiler.tier2.topology"
    COMPILER_TIER3_LOWERING = "compiler.tier3.lowering"
    COMPILER_TIER4_CACHING = "compiler.tier4.caching"

    GATE_VERIFY_PASS = "gate.verify.pass"
    GATE_VERIFY_FAIL = "gate.verify.fail"
    IMPROVEMENT_WAVE_DELTA = "improvement.wave_delta"

    PROXY_REQUEST = "proxy.request"
    PIPELINE_OPTIMIZE = "pipeline.optimize"


TRACE_KEY_CATALOG: Dict[str, str] = {
    TraceKey.MCP_CONNECT: "Agent harness connected or listed MCP tools/prompts",
    TraceKey.MCP_SESSION_START: "Optimization session started by agent harness",
    TraceKey.MCP_TURN_DISCOVERY: "Harness submitted codebase structure; AWO returned next step",
    TraceKey.MCP_TURN_TELEMETRY: "Harness submitted trace/cost stats; AWO returned plan or deep-dive",
    TraceKey.MCP_TURN_TARGETED_FETCH: "Harness submitted requested prompt/file details",
    TraceKey.MCP_TURN_WAVE_APPLY: "Harness applied optimization wave in sandbox and returned test/sample results",
    TraceKey.MCP_TURN_REMEDIATE: "Harness submitted fixes after a failed test or verification rejection",
    TraceKey.MCP_TURN_VERIFY: "Harness submitted side-by-side baseline vs optimized verification samples",
    TraceKey.MCP_TURN_STATUS: "Harness polled current session status and pending instruction",
    TraceKey.MCP_REITERATE_REMEDIATE: "AWO rejected a wave and instructed harness to fix and re-run",
    TraceKey.MCP_REITERATE_WAVE2_RECOMPILE: "AWO re-compiled Wave 2 on verified post-Wave-1 IR",
    TraceKey.MCP_SESSION_COMPLETE: "Optimization session completed with verified summary",
    TraceKey.MCP_SESSION_ABORT: "Optimization session aborted by harness or max retries",
    TraceKey.MCP_LEGACY_TOOL: "Standalone or legacy MCP tool invocation",
    TraceKey.LLM_GEMINI_CALL: "Internal AWO call to Google Gemini",
    TraceKey.LLM_OPENROUTER_CALL: "Internal AWO call to OpenRouter",
    TraceKey.LLM_GROQ_CALL: "Internal AWO call to Groq pool",
    TraceKey.LLM_JEV_CLASSIFY: "Internal fast classification call to TypeSafe or OpenRouter JEV",
    TraceKey.COMPILER_COMPILE: "Full 4-Tier compiler plan synthesis",
    TraceKey.COMPILER_TIER1_CANONICALIZE: "Tier 1 lossless canonicalization pass (handoff, bloat, prune)",
    TraceKey.COMPILER_TIER2_TOPOLOGY: "Tier 2 topology consolidation and parallelization branch pass",
    TraceKey.COMPILER_TIER3_LOWERING: "Tier 3 model routing and prompt optimization pass",
    TraceKey.COMPILER_TIER4_CACHING: "Tier 4 terminal KV-cache and semantic cache pass",
    TraceKey.GATE_VERIFY_PASS: "Behavioral equivalence verification passed",
    TraceKey.GATE_VERIFY_FAIL: "Behavioral equivalence verification rejected (triggers re-iteration)",
    TraceKey.IMPROVEMENT_WAVE_DELTA: "Measured before-vs-after improvement for a verified wave",
    TraceKey.PROXY_REQUEST: "Live OpenAI-compatible gateway proxy request",
    TraceKey.PIPELINE_OPTIMIZE: "Standalone optimize_anything or drop-in pipeline run",
}

_PHASE_KEY_MAP: Dict[str, str] = {
    "PHASE_1_DISCOVERY": TraceKey.MCP_TURN_DISCOVERY,
    "PHASE_2_TELEMETRY": TraceKey.MCP_TURN_TELEMETRY,
    "PHASE_2B_TARGETED_FETCH": TraceKey.MCP_TURN_TARGETED_FETCH,
    "PHASE_3_WAVE_APPLY": TraceKey.MCP_TURN_WAVE_APPLY,
    "PHASE_3_REMEDIATE": TraceKey.MCP_TURN_REMEDIATE,
    "PHASE_4_VERIFY": TraceKey.MCP_TURN_VERIFY,
}


def phase_to_turn_key(phase: str) -> str:
    """Map an MCP LoopPhase value cleanly to its simple `mcp.turn.*` trace key."""
    return _PHASE_KEY_MAP.get(str(phase or "").strip(), f"mcp.turn.{str(phase or 'unknown').lower()}")


def detect_harness(
    client_info: Optional[Dict[str, Any]] = None,
    *,
    user_agent: str = "",
    explicit_header: str = "",
) -> str:
    """Identify the connected coding-agent harness (antigravity, cursor, claude_code, windsurf, etc.)."""
    candidates = [
        str(explicit_header or "").strip(),
        str((client_info or {}).get("name") or "").strip(),
        str(user_agent or "").strip(),
    ]
    joined = " ".join(c for c in candidates if c).lower()
    if not joined:
        return "unknown"
    if "antigravity" in joined:
        return "antigravity"
    if "cursor" in joined:
        return "cursor"
    if "claude" in joined:
        return "claude_code"
    if "windsurf" in joined or "codeium" in joined:
        return "windsurf"
    if "vscode" in joined or "vs code" in joined or "copilot" in joined:
        return "vscode"
    if "cli" in joined or "awo-cli" in joined:
        return "cli"
    raw = candidates[0] or candidates[1] or candidates[2]
    clean = "".join(ch if ch.isalnum() or ch in ("_", "-") else "_" for ch in raw.strip().lower()).strip("_")
    return clean[:48] or "unknown"
