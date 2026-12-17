"""
Never-throwing recorder helpers bridging MCP, LLM/JEV providers, Compiler, Gate, and Proxy
into `AdminTraceStore`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

from awo.config import AWOSettings, scrub_secrets
from awo.tracing.context import current_trace_context, get_active_harness
from awo.tracing.keys import TraceKey, phase_to_turn_key
from awo.tracing.store import AdminTraceStore

_PHASE_COMPLETED_DESC = {
    "PHASE_1_DISCOVERY": "Codebase AST discovery & workflow node mapping",
    "PHASE_2_TELEMETRY": "Local trace aggregation & field utilization statistics",
    "PHASE_2B_TARGETED_FETCH": "Targeted prompt, schema, and source-snippet extraction",
    "PHASE_3_WAVE_APPLY": "Sandbox patch application & test execution",
    "PHASE_3_REMEDIATE": "Sandbox remediation after test/verification feedback",
    "PHASE_4_VERIFY": "Side-by-side baseline vs optimized verification sampling",
}


def _tracing_enabled() -> bool:
    if os.environ.get("AWO_ADMIN_TRACE_DISABLE", "").strip() == "1":
        return False
    raw = os.environ.get("AWO_ADMIN_TRACE_ENABLED", "").strip().lower()
    if raw in ("0", "false", "no", "off"):
        return False
    return True


def _resolve_db_path(explicit: Optional[Path] = None) -> Path:
    if explicit is not None:
        return Path(explicit)
    ctx = current_trace_context()
    if ctx is not None and ctx.db_path is not None:
        return Path(ctx.db_path)
    return AWOSettings.from_env().resolved_db_path()


def record_trace(
    *,
    trace_key: str,
    session_id: Optional[str] = None,
    workflow_name: str = "",
    harness: Optional[str] = None,
    turn_number: Optional[int] = None,
    caller: Optional[str] = None,
    status: str = "ok",
    title: str = "",
    latency_ms: float = 0.0,
    cost_usd: float = 0.0,
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    model_id: str = "",
    provider: str = "",
    input_data: Any = None,
    output_data: Any = None,
    metrics: Optional[Dict[str, Any]] = None,
    error: str = "",
    db_path: Optional[Path] = None,
) -> Optional[Dict[str, Any]]:
    if not _tracing_enabled():
        return None
    try:
        ctx = current_trace_context()
        eff_sid = session_id or (ctx.session_id if ctx and ctx.session_id else "global")
        eff_wf = workflow_name or (ctx.workflow_name if ctx else "")
        eff_har = harness or get_active_harness()
        eff_turn = int(turn_number if turn_number is not None else (ctx.turn_number if ctx else 0))
        eff_caller = caller or (ctx.caller if ctx else "")
        store = AdminTraceStore(_resolve_db_path(db_path))
        try:
            return store.record_event(
                session_id=eff_sid, trace_key=trace_key, workflow_name=eff_wf, harness=eff_har,
                turn_number=eff_turn, caller=eff_caller, status=status, title=title,
                latency_ms=latency_ms, cost_usd=cost_usd, prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens, model_id=model_id, provider=provider,
                input_data=input_data, output_data=output_data, metrics=metrics, error=error,
            )
        finally:
            store.close()
    except Exception:
        return None


def record_mcp_turn(
    *,
    session_id: str,
    workflow_name: str,
    phase_in: str,
    observation: Dict[str, Any],
    directive: Optional[Dict[str, Any]] = None,
    latency_ms: float = 0.0,
    turn_number: int = 0,
    status: str = "ok",
    error: str = "",
    harness: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> None:
    d = directive or {}
    phase_out = str(d.get("phase") or "")
    out_status = str(d.get("status") or status)
    instr_completed = _PHASE_COMPLETED_DESC.get(phase_in, f"Completed {phase_in}") if status == "ok" else f"Failed {phase_in}"
    tkey = phase_to_turn_key(phase_in)
    record_trace(
        trace_key=tkey, session_id=session_id, workflow_name=workflow_name, harness=harness,
        turn_number=turn_number, caller="mcp.loop", status=status,
        title=f"MCP Turn {turn_number or ''}: {phase_in} -> {phase_out or status}".strip(),
        latency_ms=latency_ms,
        input_data={"phase_in": phase_in, "harness_response": observation},
        output_data={
            "phase_out": phase_out, "status": out_status, "instruction_completed": instr_completed,
            "awo_instruction": d.get("instruction", ""), "next_tool": d.get("next_tool", ""),
            "wave_index": d.get("wave_index"), "total_waves": d.get("total_waves"),
            "candidate_count": len(d.get("directives") or []), "remediation": d.get("remediation"),
            "summary": d.get("summary"),
        },
        metrics={"wave_index": d.get("wave_index"), "directives_issued": len(d.get("directives") or [])},
        error=error, db_path=db_path,
    )
    if phase_out == "PHASE_3_REMEDIATE":
        rem = d.get("remediation") or {}
        record_trace(
            trace_key=TraceKey.MCP_REITERATE_REMEDIATE, session_id=session_id, workflow_name=workflow_name,
            harness=harness, turn_number=turn_number, caller="mcp.loop", status="reiterate",
            title=f"Re-iterate requested ({rem.get('reason_code') or 'REMEDIATE'})",
            output_data={"awo_instruction": d.get("instruction", ""), "remediation": rem},
            metrics={"reason_code": rem.get("reason_code")}, db_path=db_path,
        )
    elif phase_out == "COMPLETED":
        summary = d.get("summary") or {}
        record_trace(
            trace_key=TraceKey.MCP_SESSION_COMPLETE, session_id=session_id, workflow_name=workflow_name,
            harness=harness, turn_number=turn_number, caller="mcp.loop", status="ok",
            title=f"Session Completed: {workflow_name or session_id}",
            output_data={"awo_instruction": d.get("instruction", ""), "summary": summary},
            metrics={
                "waves_verified": summary.get("waves_verified", 0),
                "estimated_monthly_savings_usd": summary.get("estimated_monthly_savings_usd", 0.0),
            },
            db_path=db_path,
        )


def record_llm_call(
    *,
    provider: str,
    model_id: str,
    caller: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    cached_tokens: int = 0,
    cost_usd: float = 0.0,
    latency_ms: float = 0.0,
    status: str = "ok",
    error: str = "",
    prompt_preview: str = "",
    output_preview: str = "",
    db_path: Optional[Path] = None,
) -> None:
    p_low = str(provider or "").lower()
    tkey = (
        TraceKey.LLM_GEMINI_CALL if "gemini" in p_low
        else (TraceKey.LLM_OPENROUTER_CALL if "openrouter" in p_low else TraceKey.LLM_GROQ_CALL)
    )
    record_trace(
        trace_key=tkey, caller=caller or "llm.complete", status=status,
        title=f"{provider} -> {model_id}", latency_ms=latency_ms, cost_usd=cost_usd,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens, model_id=model_id, provider=provider,
        input_data={"prompt_preview": scrub_secrets(str(prompt_preview or "")[:400])},
        output_data={"output_preview": scrub_secrets(str(output_preview or "")[:400])},
        metrics={"cached_tokens": int(cached_tokens or 0)}, error=error, db_path=db_path,
    )


def record_jev_call(
    *,
    backend: str,
    model_id: str,
    caller: str = "",
    question_count: int = 0,
    latency_ms: float = 0.0,
    cost_usd: float = 0.0,
    status: str = "ok",
    answers_summary: Any = None,
    error: str = "",
    db_path: Optional[Path] = None,
) -> None:
    record_trace(
        trace_key=TraceKey.LLM_JEV_CLASSIFY, caller=caller or "llm.jev", status=status,
        title=f"JEV ({backend}) {question_count} question(s)", latency_ms=latency_ms, cost_usd=cost_usd,
        model_id=model_id, provider=backend,
        input_data={"question_count": question_count}, output_data={"answers": answers_summary},
        metrics={"question_count": question_count}, error=error, db_path=db_path,
    )


def record_compiler_run(
    workflow_id: str,
    compiled: Any,
    plan: Any,
    latency_ms: float,
    *,
    db_path: Optional[Path] = None,
) -> None:
    summary = dict(getattr(plan, "summary", {}) or {})
    record_trace(
        trace_key=TraceKey.COMPILER_COMPILE, workflow_name=workflow_id, caller="compiler.pass_manager",
        status="ok", title=f"Compiler Plan: {len(getattr(plan, 'candidates', []) or [])} candidate(s)",
        latency_ms=latency_ms,
        output_data={"selected_branch": getattr(plan, "selected_branch_id", ""), "summary": summary},
        metrics={
            "estimated_monthly_savings_usd": getattr(plan, "estimated_total_monthly_savings_usd", 0.0),
            "candidate_count": len(getattr(plan, "candidates", []) or []),
        },
        db_path=db_path,
    )
    tier_map = {
        "canonicalize": TraceKey.COMPILER_TIER1_CANONICALIZE,
        "topology": TraceKey.COMPILER_TIER2_TOPOLOGY,
        "lowering": TraceKey.COMPILER_TIER3_LOWERING,
        "caching": TraceKey.COMPILER_TIER4_CACHING,
    }
    for stage in getattr(plan, "pass_lineage", []) or []:
        tname = str(stage.get("tier") if isinstance(stage, dict) else getattr(stage, "tier", ""))
        tk = tier_map.get(tname)
        if not tk:
            continue
        emitted = stage.get("candidates_emitted", []) if isinstance(stage, dict) else getattr(stage, "candidates_emitted", [])
        record_trace(
            trace_key=tk, workflow_name=workflow_id, caller=f"compiler.{tname}", status="ok",
            title=f"Tier {tname}: {len(emitted)} candidate(s)",
            output_data=stage if isinstance(stage, dict) else stage.model_dump(),
            db_path=db_path,
        )


def record_gate_and_improvement(
    session_id: str,
    workflow_id: str,
    wave_index: int,
    rep: Any,
    pairs: Sequence[Any],
    *,
    latency_ms: float = 0.0,
    db_path: Optional[Path] = None,
) -> None:
    passed = bool(getattr(rep, "passed", False))
    gate_key = TraceKey.GATE_VERIFY_PASS if passed else TraceKey.GATE_VERIFY_FAIL
    record_trace(
        trace_key=gate_key, session_id=session_id, workflow_name=workflow_id, caller="gate.verify",
        status="ok" if passed else "failed",
        title=f"Wave {wave_index + 1} Verification {'PASSED' if passed else 'FAILED'}",
        latency_ms=latency_ms,
        output_data={
            "wave_index": wave_index, "passed": passed,
            "decision_flips": getattr(rep, "tier1_decision_flips", 0),
            "sample_count": getattr(rep, "sample_count", len(pairs)),
            "failures": list(getattr(rep, "failures", []) or []),
        },
        metrics={
            "cost_delta_pct": getattr(rep, "cost_delta_pct", 0.0),
            "latency_delta_pct": getattr(rep, "latency_delta_pct", 0.0),
        },
        db_path=db_path,
    )
    if passed:
        base_c = sum(float(getattr(p, "baseline_cost_usd", 0.0)) for p in pairs)
        opt_c = sum(float(getattr(p, "optimized_cost_usd", 0.0)) for p in pairs)
        base_l = sum(float(getattr(p, "baseline_latency_ms", 0.0)) for p in pairs)
        opt_l = sum(float(getattr(p, "optimized_latency_ms", 0.0)) for p in pairs)
        tok_sav = sum(max(0, int(getattr(p, "baseline_tokens", 0)) - int(getattr(p, "optimized_tokens", 0))) for p in pairs)
        record_trace(
            trace_key=TraceKey.IMPROVEMENT_WAVE_DELTA, session_id=session_id, workflow_name=workflow_id,
            caller="gate.improvement", status="ok",
            title=f"Wave {wave_index + 1} Improvement: cost {getattr(rep, 'cost_delta_pct', 0.0):+.1f}%, latency {getattr(rep, 'latency_delta_pct', 0.0):+.1f}%",
            metrics={
                "wave_index": wave_index, "tokens_saved": tok_sav,
                "baseline_cost_usd": round(base_c, 6), "optimized_cost_usd": round(opt_c, 6),
                "baseline_latency_ms": round(base_l, 2), "optimized_latency_ms": round(opt_l, 2),
                "cost_delta_pct": float(getattr(rep, "cost_delta_pct", 0.0)),
                "latency_delta_pct": float(getattr(rep, "latency_delta_pct", 0.0)),
            },
            db_path=db_path,
        )


def record_wave2_recompile(
    session_id: str,
    workflow_id: str,
    fresh_count: int,
    causal_pins: Sequence[str],
    *,
    db_path: Optional[Path] = None,
) -> None:
    record_trace(
        trace_key=TraceKey.MCP_REITERATE_WAVE2_RECOMPILE, session_id=session_id, workflow_name=workflow_id,
        caller="mcp.wave2_recompile", status="ok",
        title=f"Wave 2 re-compiled on post-Wave-1 IR ({fresh_count} candidate(s))",
        metrics={"fresh_candidates": fresh_count, "causal_pins": list(causal_pins)},
        db_path=db_path,
    )


def record_proxy_trace(
    *,
    workflow_id: str,
    requested_model: str,
    routed_model: str,
    cache_status: str,
    latency_ms: float,
    prompt_tokens: int,
    completion_tokens: int,
    baseline_cost_usd: float,
    optimized_cost_usd: float,
    saved_usd: float,
    provider: str,
    route_reason: str = "",
    db_path: Optional[Path] = None,
) -> None:
    record_trace(
        trace_key=TraceKey.PROXY_REQUEST, session_id=f"proxy_{workflow_id}", workflow_name=workflow_id,
        harness="proxy_api", caller="proxy.completions", status="ok",
        title=f"Proxy {requested_model} -> {routed_model} ({cache_status})",
        latency_ms=latency_ms, cost_usd=optimized_cost_usd,
        prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
        model_id=routed_model, provider=provider,
        metrics={
            "cache_status": cache_status, "route_reason": route_reason,
            "baseline_cost_usd": baseline_cost_usd, "saved_usd": saved_usd,
        },
        db_path=db_path,
    )
