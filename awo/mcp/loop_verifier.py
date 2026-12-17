"""
Verification Gate runner, Remediation/Completion Directive Builders & Savings Persistence
for AWO MCP Instructor Mode.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from awo.billing.savings_ledger import SavingsLedger
from awo.config import AWOSettings, run_coro_safely
from awo.engine.activity_log import emit_activity
from awo.engine.session_store import SessionStore, attach_verification_to_session, save_dynamic_session
from awo.evaluation.gate import VerificationGate, build_openrouter_judge_callable
from awo.ir.models import OptimizationCandidate, VerificationReport, WorkflowGraph, WorkflowStats
from awo.mcp.directive_builder import sanitize_outbound_text
from awo.mcp.routing_probes import confirm_verified_routing_pins
from awo.mcp.loop_models import DirectiveEnvelope, ExecutionVerificationSubmission, LoopPhase
from awo.mcp.loop_store import LoopStateRecord
from awo.optimizers.pass_manager import AWOPassManager
from awo.optimizers.pass_models import WorkflowState, compute_state_hash
from awo.optimizers.pass_virtual import apply_virtual_wave_candidates
from awo.providers.base import BaseLLMProvider, GeminiConfigError, OpenRouterConfigError, create_provider
from awo.reports.final_report import enrich_verification_with_pairs
from awo.sandbox.shadow_runner import ShadowSamplePair
from awo.tracing import record_gate_and_improvement, record_wave2_recompile


def usable_api_key(secret: Any) -> bool:
    raw = secret.get_secret_value().strip() if secret else ""
    return bool(raw and not raw.startswith("your_") and not raw.startswith("sk-or-v1-test"))


def resolve_optimizer_provider(cfg: AWOSettings) -> str:
    if cfg.llm_provider == "openrouter" or (cfg.llm_provider == "auto" and usable_api_key(cfg.openrouter_api_key)):
        return "openrouter"
    if cfg.llm_provider == "gemini" or (cfg.llm_provider == "auto" and usable_api_key(cfg.gemini_api_key)):
        return "gemini"
    if cfg.llm_provider == "groq":
        return "groq"
    return "openrouter"


def create_loop_provider(provider_name: str, cfg: AWOSettings) -> Optional[BaseLLMProvider]:
    try:
        if provider_name == "gemini" and usable_api_key(cfg.gemini_api_key):
            return create_provider(cfg, provider_name="gemini")
        if provider_name == "openrouter" and usable_api_key(cfg.openrouter_api_key):
            return create_provider(cfg, provider_name="openrouter")
    except (OpenRouterConfigError, GeminiConfigError):
        return None
    return None


def merge_wave_diffs(existing: List[Dict[str, Any]], incoming: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Merge diff entries cleanly, deduplicating by `file_path` so retries never leave stale duplicates."""
    merged: Dict[str, Dict[str, Any]] = {}
    order: List[str] = []
    for item in [*existing, *incoming]:
        if not isinstance(item, dict):
            continue
        key = str(item.get("file_path") or f"_idx_{len(order)}")
        if key not in merged:
            order.append(key)
        merged[key] = dict(item)
    return [merged[k] for k in order]


def evaluate_wave_samples(
    rec: LoopStateRecord,
    candidate_ids: List[str],
    pairs: List[ShadowSamplePair],
    cfg: AWOSettings,
    *,
    judge_callable: Optional[Callable[[Any, Any], Dict[str, Any]]] = None,
) -> VerificationReport:
    """Evaluate baseline-vs-sandbox samples across deterministic + optional LLM judge gates."""
    prov = None
    eff_judge = judge_callable
    if eff_judge is None:
        target_prov = (
            rec.provider
            if rec.provider in ("openrouter", "gemini")
            else resolve_optimizer_provider(cfg)
        )
        prov = create_loop_provider(target_prov, cfg)
        if prov is not None:
            eff_judge = build_openrouter_judge_callable(prov)

    exp_fields = (rec.metadata.get("constraints") or {}).get("explicit_decision_fields")
    try:
        try:
            return VerificationGate().evaluate(
                rec.workflow_id,
                candidate_ids,
                pairs,
                explicit_decision_fields=exp_fields,
                judge_callable=eff_judge,
                grey_zone_only=True,
                emit_admin_trace=False,
            )
        except Exception:
            if eff_judge is None:
                raise
            return VerificationGate().evaluate(
                rec.workflow_id,
                candidate_ids,
                pairs,
                explicit_decision_fields=exp_fields,
                judge_callable=None,
                emit_admin_trace=False,
            )
    finally:
        if prov is not None:
            try:
                run_coro_safely(prov.aclose())
            except Exception:
                pass


def record_verified_wave(
    db: Path,
    rec: LoopStateRecord,
    pairs: List[ShadowSamplePair],
    rep: VerificationReport,
    diffs: List[Dict[str, Any]],
) -> None:
    """Persist verified savings in `SavingsLedger` and sync `SessionStore` for 2D Pixel Office."""
    attach_verification_to_session(
        db_path=db,
        workflow_id=rec.workflow_id,
        verification=enrich_verification_with_pairs(rep.model_dump(), pairs),
        session_id=rec.session_id,
        source="mcp_agent",
    )
    record_gate_and_improvement(rec.session_id, rec.workflow_id, rec.current_wave_idx, rep, pairs, db_path=db)
    if not rep.passed:
        return

    rec.metadata.setdefault("wave_verifications", []).append(
        {
            "wave_index": rec.current_wave_idx,
            "passed": rep.passed,
            "sample_count": rep.sample_count,
            "flips": rep.tier1_decision_flips,
            "cost_delta_pct": rep.cost_delta_pct,
        }
    )

    base_c = sum(p.baseline_cost_usd for p in pairs)
    opt_c = sum(p.optimized_cost_usd for p in pairs)
    tok_sav = sum(max(0, p.baseline_tokens - p.optimized_tokens) for p in pairs)
    if base_c > opt_c or tok_sav > 0:
        ledger = SavingsLedger(db)
        try:
            ledger.record_saving(
                tenant_id="default", workflow_id=rec.workflow_id, mechanism="mcp_sandbox_wave",
                model_requested="baseline", model_routed=f"wave_{rec.current_wave_idx + 1}",
                tokens_saved=tok_sav, baseline_cost_usd=base_c, optimized_cost_usd=max(0.0, min(base_c, opt_c)),
            )
        finally:
            ledger.close()

    approved = [str(c.get("candidate_id")) for w in rec.waves[: rec.current_wave_idx + 1] for c in w if c.get("candidate_id")]
    save_dynamic_session(
        db_path=db, session_id=rec.session_id, workflow_id=rec.workflow_id, source="mcp_agent", provider=rec.provider,
        diffs=diffs or None, metadata={"sandbox_workspace_id": rec.sandbox_workspace_id, "promotion_mode": rec.promotion_mode},
    )
    store = SessionStore(db)
    try:
        store.update_approved_candidates(rec.session_id, approved)
    finally:
        store.close()
    confirm_verified_routing_pins(db, rec.workflow_id, rec.waves, rec.current_wave_idx, rep)


def record_verification_causal_pins(
    rec: LoopStateRecord,
    wave_cands: List[Dict[str, Any]],
    pairs: List[ShadowSamplePair],
    rep: VerificationReport,
) -> List[str]:
    """Append failing node IDs to monotonic `causal_pins` so re-compilations never retry broken edits."""
    if rep.passed:
        return list(rec.metadata.get("causal_pins") or [])
    pins: List[str] = list(rec.metadata.get("causal_pins") or [])
    flipped = {
        str(p.node_id)
        for p in pairs
        if p.node_id and p.baseline_output != p.optimized_output
    }
    candidates = flipped or {str(n) for c in wave_cands for n in (c.get("target_nodes") or []) if n}
    for nid in sorted(candidates):
        if nid and nid not in pins:
            pins.append(nid)
    rec.metadata["causal_pins"] = pins
    return pins


def recompile_wave_two_on_post_wave_one(
    rec: LoopStateRecord,
    wave1_cands: List[Dict[str, Any]],
    pairs: List[ShadowSamplePair],
    cfg: AWOSettings,
    db: Path,
) -> List[Dict[str, Any]]:
    """Re-compile Tier 3 + Tier 4 on the verified post-Wave-1 virtual IR + sandbox sample telemetry."""
    del cfg
    if not rec.graph:
        return []
    g = WorkflowGraph(**rec.graph)
    st = WorkflowStats(**rec.stats) if rec.stats else WorkflowStats(workflow_id=rec.workflow_id)
    pins = [str(p) for p in (rec.metadata.get("causal_pins") or []) if p]
    state = WorkflowState(graph=g, stats=st, causal_pins=pins)
    state.state_hash = compute_state_hash(state)
    cands_w1 = [OptimizationCandidate(**c) for c in wave1_cands]
    post_w1 = apply_virtual_wave_candidates(state, cands_w1)

    for p in pairs:
        nid = str(p.node_id or "")
        ns = post_w1.stats.node_stats.get(nid)
        if ns is None:
            for n in post_w1.graph.nodes:
                if nid in (n.metadata or {}).get("merged_from", []):
                    ns = post_w1.stats.node_stats.get(n.node_id)
                    break
        if ns is not None:
            if p.optimized_latency_ms > 0:
                ns.mean_latency_ms = float(p.optimized_latency_ms)
            if p.optimized_cost_usd > 0:
                ns.mean_cost_usd = float(p.optimized_cost_usd)

    compiled = AWOPassManager().compile(
        post_w1.graph, post_w1.stats, [],
        provider=rec.provider, start_tier="lowering", causal_pins=pins,
        routing_db_path=db, use_llm_reasoning=False,
    )
    cons = rec.metadata.get("constraints") or {}
    excl_nodes = {str(n) for n in (cons.get("exclude_nodes") or [])}
    excl_dims = {str(d) for d in (cons.get("excluded_dimensions") or [])}
    sel_b = next((b for b in compiled.branches if b.branch_id == compiled.selected_branch_id), compiled.branches[0] if compiled.branches else None)
    fresh = [
        c.model_dump() for c in (sel_b.candidates if sel_b else [])
        if c.dimension not in excl_dims
        and not any(n in excl_nodes for n in c.target_nodes)
        and c.estimated_savings_usd_per_1k_runs >= 0
    ]
    rec.metadata["post_wave1_graph"] = post_w1.graph.model_dump()
    rec.metadata["wave2_recompiled"] = True
    emit_activity(
        db_path=db, session_id=rec.session_id, source="mcp_agent", stage="optimize",
        status="completed", title="Wave 2 Re-Compiled on Post-Wave-1 IR",
        detail=f"{len(fresh)} lowering/caching candidate(s) synthesized", metrics={"wave2_candidates": len(fresh)},
    )
    record_wave2_recompile(rec.session_id, rec.workflow_id, len(fresh), pins, db_path=db)
    return fresh


def build_verify_directive(rec: LoopStateRecord, token: str) -> DirectiveEnvelope:
    return DirectiveEnvelope(
        session_id=rec.session_id,
        step_token=token,
        phase=LoopPhase.PHASE_4_VERIFY,
        status="CONTINUE",
        execution_target="client_sandbox",
        sandbox_workspace_id=rec.sandbox_workspace_id,
        promotion_mode=rec.promotion_mode,  # type: ignore[arg-type]
        wave_index=rec.current_wave_idx,
        instruction=(
            f"Tests passed in '{rec.sandbox_workspace_id}'. Now execute 5-10 representative inputs side-by-side "
            "against the untouched main codebase (`baseline_output`) vs sandbox (`optimized_output`) and submit `samples` via `awo_submit_observation`."
        ),
        required_fields=["wave_index", "sandbox_workspace_id", "main_repo_untouched", "tests_passed", "samples"],
        submission_schema=ExecutionVerificationSubmission.model_json_schema(),
    )


def build_remediate_directive(
    rec: LoopStateRecord,
    token: str,
    code: str,
    instruction: str,
    steps: str,
    remediation_payload: Optional[Dict[str, Any]] = None,
) -> DirectiveEnvelope:
    return DirectiveEnvelope(
        session_id=rec.session_id,
        step_token=token,
        phase=LoopPhase.PHASE_3_REMEDIATE,
        status="CONTINUE",
        execution_target="client_sandbox",
        sandbox_workspace_id=rec.sandbox_workspace_id,
        promotion_mode=rec.promotion_mode,  # type: ignore[arg-type]
        wave_index=rec.current_wave_idx,
        instruction=instruction,
        required_fields=["wave_index", "sandbox_workspace_id", "main_repo_untouched", "tests_passed", "samples"],
        submission_schema=ExecutionVerificationSubmission.model_json_schema(),
        remediation=remediation_payload or {"verdict": "REJECTED", "reason_code": code, "remediation_steps": steps},
    )


def build_completed_directive(rec: LoopStateRecord, token: str, note: str = "") -> DirectiveEnvelope:
    promo_msg = (
        f"All verified optimizations reside safely inside sandbox '{rec.sandbox_workspace_id}' for human review/merge (main codebase untouched)."
        if rec.promotion_mode == "sandbox_only"
        else f"All verification checks passed. You may now promote verified diffs from '{rec.sandbox_workspace_id}' into the main codebase."
    )
    plan = rec.plan or {}
    return DirectiveEnvelope(
        session_id=rec.session_id,
        step_token=token,
        phase=LoopPhase.COMPLETED,
        status="COMPLETED",
        execution_target="none",
        sandbox_workspace_id=rec.sandbox_workspace_id,
        promotion_mode=rec.promotion_mode,  # type: ignore[arg-type]
        instruction=f"{note + ' ' if note else ''}{promo_msg}",
        next_tool="none",
        summary={
            "workflow_id": rec.workflow_id,
            "sandbox_workspace_id": rec.sandbox_workspace_id,
            "main_repo_untouched": True,
            "promotion_mode": rec.promotion_mode,
            "waves_verified": rec.current_wave_idx,
            "estimated_monthly_savings_usd": plan.get("estimated_total_monthly_savings_usd", 0.0),
            "promotion_note": promo_msg,
        },
    )


def build_aborted_directive(rec: LoopStateRecord, token: str, reason: str = "") -> DirectiveEnvelope:
    return DirectiveEnvelope(
        session_id=rec.session_id,
        step_token=token,
        phase=LoopPhase.ABORTED,
        status="ABORTED",
        execution_target="none",
        sandbox_workspace_id=rec.sandbox_workspace_id,
        promotion_mode=rec.promotion_mode,  # type: ignore[arg-type]
        instruction=f"Session aborted. Clean up temporary sandbox '{rec.sandbox_workspace_id}'; main codebase remains untouched.",
        next_tool="none",
        summary={"reason": sanitize_outbound_text(reason or "aborted_by_caller")},
    )
