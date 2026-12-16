"""
Stateful Black-Box Instructor Engine driving external coding agents over MCP.
Manages multi-turn state transitions, conditional Phase 2b deep-dives, client-sandbox
enforcement, wave scheduling via `OptimizationOrchestrator`, verification, and UI sync.
"""

from __future__ import annotations

import hmac
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import uuid

from awo.config import AWOSettings, run_coro_safely
from awo.engine.activity_log import emit_activity
from awo.engine.session_store import save_dynamic_session
from awo.ir.context_models import DeepContextAuditReport
from awo.ir.models import ExecutionTrace, OptimizationCandidate, OptimizationPlan, WorkflowGraph, WorkflowStats
from awo.mcp.directive_builder import (
    build_discovery_directive,
    build_targeted_fetch_directive,
    build_telemetry_directive,
    build_wave_apply_directive,
    format_verification_rejection,
    new_step_token,
    sanitize_outbound_text,
    translate_candidate_to_directive,
)
from awo.mcp.ir_assembler import (
    assemble_workflow_graph,
    assemble_workflow_stats_and_traces,
    identify_targeted_fetch_nodes,
)
from awo.mcp.loop_models import (
    DirectiveEnvelope,
    DiscoverySubmission,
    ExecutionVerificationSubmission,
    LoopPhase,
    TargetedDetailsSubmission,
    TelemetrySubmission,
)
from awo.mcp.loop_store import LoopStateRecord, LoopStore
from awo.mcp.loop_verifier import (
    build_aborted_directive,
    build_completed_directive,
    build_remediate_directive,
    build_verify_directive,
    create_loop_provider,
    evaluate_wave_samples,
    merge_wave_diffs,
    recompile_wave_two_on_post_wave_one,
    record_verification_causal_pins,
    record_verified_wave,
    resolve_optimizer_provider as _resolve_optimizer_provider,
)
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.optimizers.prompt_opt import build_openrouter_reflect_fn
from awo.reports.context_audit import render_context_audit_markdown
from awo.sandbox.shadow_runner import ShadowSamplePair

_WAVE_1_DIMS = frozenset({"data_handoff", "parallelization", "topology", "context_bloat"})
DEFAULT_MAX_REMEDIATION_ATTEMPTS = 5


def _partition_waves(plan: OptimizationPlan, constraints: Optional[Dict[str, Any]] = None) -> List[List[Dict[str, Any]]]:
    excl_nodes = {str(n) for n in ((constraints or {}).get("exclude_nodes") or [])}
    excl_dims = {str(d) for d in ((constraints or {}).get("excluded_dimensions") or [])}
    include_spec = bool((constraints or {}).get("include_speculative", False))
    blocked: set[str] = set()
    chosen: List[OptimizationCandidate] = []
    for c in plan.candidates:
        is_spec = c.estimated_savings_usd_per_1k_runs < 0 or (c.evidence or {}).get("subtype") == "speculative_readonly_overlap"
        if is_spec and not include_spec:
            continue
        if c.candidate_id in blocked or c.dimension in excl_dims or any(n in excl_nodes for n in c.target_nodes):
            continue
        chosen.append(c)
        blocked.update(c.conflicts_with)
    w1 = [c.model_dump() for c in chosen if c.dimension in _WAVE_1_DIMS]
    w2 = [c.model_dump() for c in chosen if c.dimension not in _WAVE_1_DIMS]
    return [w for w in (w1, w2) if w]


class InstructorLoopEngine:
    """Server-driven optimization coordinator instructing local sandboxed coding agents."""

    def __init__(self, db_path: Optional[Path] = None, *, judge_callable: Optional[Callable[[Any, Any], Dict[str, Any]]] = None) -> None:
        self._explicit_db = Path(db_path) if db_path is not None else None
        self._judge_callable = judge_callable

    def _db_path(self) -> Path:
        return self._explicit_db if self._explicit_db is not None else AWOSettings.from_env().resolved_db_path()

    def _run_plan(
        self, graph: WorkflowGraph, stats: WorkflowStats, traces: List[ExecutionTrace], provider: str, volume: int, cfg: AWOSettings,
        *, causal_pins: Optional[List[str]] = None,
    ) -> OptimizationPlan:
        prov = create_loop_provider(provider, cfg)
        reflect_fn = build_openrouter_reflect_fn(prov, db_path=self._db_path()) if prov is not None else None
        try:
            return OptimizationOrchestrator().build_plan(
                graph, stats, traces, provider=provider, monthly_run_volume=volume,
                reflect_fn=reflect_fn, llm_provider=prov, use_llm_reasoning=(prov is not None),
                routing_db_path=self._db_path(), causal_pins=causal_pins,
            )
        finally:
            if prov is not None:
                try:
                    run_coro_safely(prov.aclose())
                except Exception:
                    pass

    def begin_session(
        self,
        *,
        workflow_name: str,
        workspace_type: str = "local",
        monthly_run_volume: int = 100_000,
        promotion_mode: str = "sandbox_only",
        target_constraints: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        cfg = AWOSettings.from_env()
        db = self._db_path()
        prov = _resolve_optimizer_provider(cfg)
        sid = f"loop_{uuid.uuid4().hex[:10]}"
        token = new_step_token()
        sandbox_id = f".awo_sandbox/{sid}"
        promo = "promote_after_gate" if promotion_mode == "promote_after_gate" else "sandbox_only"

        directive = build_discovery_directive(sid, token, workflow_name, sandbox_id, promo)
        directive_dict = directive.model_dump(mode="json")
        rec = LoopStateRecord(
            session_id=sid,
            workflow_id=workflow_name or sid,
            provider=prov,
            monthly_run_volume=max(1, int(monthly_run_volume)),
            promotion_mode=promo,
            current_phase=LoopPhase.PHASE_1_DISCOVERY.value,
            active_step_token=token,
            sandbox_workspace_id=sandbox_id,
            last_directive=directive_dict,
            metadata={"workspace_type": workspace_type, "constraints": target_constraints or {}},
        )
        store = LoopStore(db)
        try:
            store.save(rec)
        finally:
            store.close()

        emit_activity(db_path=db, session_id=sid, source="mcp_agent", stage="ingest", status="started", title=f"Instructor Loop Started: {workflow_name}", detail=f"mode={promo} sandbox={sandbox_id}")
        save_dynamic_session(db_path=db, session_id=sid, workflow_id=workflow_name or sid, source="mcp_agent", provider=prov, metadata={"loop_phase": rec.current_phase, "sandbox_workspace_id": sandbox_id})
        return directive_dict

    def get_status(self, session_id: str) -> Dict[str, Any]:
        store = LoopStore(self._db_path())
        try:
            rec = store.get(session_id)
        finally:
            store.close()
        if rec is None:
            raise ValueError(f"Unknown optimization session '{session_id}'.")
        return {
            "session_id": rec.session_id,
            "workflow_id": rec.workflow_id,
            "current_phase": rec.current_phase,
            "sandbox_workspace_id": rec.sandbox_workspace_id,
            "promotion_mode": rec.promotion_mode,
            "current_wave_index": rec.current_wave_idx,
            "total_waves": len(rec.waves),
            "pending_directive": rec.last_directive,
        }

    def abort_session(self, session_id: str, reason: str = "") -> Dict[str, Any]:
        db = self._db_path()
        store = LoopStore(db)
        try:
            rec = store.get(session_id)
            if rec is None:
                raise ValueError(f"Unknown optimization session '{session_id}'.")
            rec.current_phase = LoopPhase.ABORTED.value
            rec.active_step_token = new_step_token()
            env = build_aborted_directive(rec, rec.active_step_token, reason=reason)
            rec.last_directive = env.model_dump(mode="json")
            store.save(rec)
        finally:
            store.close()
        emit_activity(db_path=db, session_id=session_id, source="mcp_agent", stage="abort", status="failed", title="Instructor Loop Aborted", detail=reason or "aborted")
        return rec.last_directive

    def submit_observation(self, *, session_id: str, step_token: str, phase: str, observation: Dict[str, Any]) -> Dict[str, Any]:
        db = self._db_path()
        cfg = AWOSettings.from_env()
        phase_val = phase.value if isinstance(phase, LoopPhase) else str(phase)
        store = LoopStore(db)
        try:
            rec = store.get(session_id)
            if rec is None:
                raise ValueError(f"Unknown optimization session '{session_id}'.")
            if rec.current_phase in (LoopPhase.COMPLETED.value, LoopPhase.ABORTED.value):
                return rec.last_directive
            if not hmac.compare_digest(str(step_token or ""), rec.active_step_token):
                raise ValueError("Invalid or expired step_token; call `awo_get_session_status` to resume cleanly.")
            if phase_val != rec.current_phase:
                return rec.last_directive

            if phase_val == LoopPhase.PHASE_1_DISCOVERY.value:
                env = self._handle_discovery(rec, DiscoverySubmission(**observation), db)
            elif phase_val == LoopPhase.PHASE_2_TELEMETRY.value:
                env = self._handle_telemetry(rec, TelemetrySubmission(**observation), db, cfg)
            elif phase_val == LoopPhase.PHASE_2B_TARGETED_FETCH.value:
                env = self._handle_targeted(rec, TargetedDetailsSubmission(**observation), db, cfg)
            elif phase_val in (LoopPhase.PHASE_3_WAVE_APPLY.value, LoopPhase.PHASE_3_REMEDIATE.value, LoopPhase.PHASE_4_VERIFY.value):
                env = self._handle_wave_execution(rec, ExecutionVerificationSubmission(**observation), db, cfg)
            else:
                raise ValueError(f"Unsupported loop phase '{phase_val}'.")

            rec.last_directive = env.model_dump(mode="json")
            store.save(rec)
            return rec.last_directive
        finally:
            store.close()

    def _handle_discovery(self, rec: LoopStateRecord, sub: DiscoverySubmission, db: Path) -> DirectiveEnvelope:
        rec.metadata["discovery_submission"] = sub.model_dump()
        graph = assemble_workflow_graph(rec.workflow_id, sub)
        rec.graph = graph.model_dump()
        rec.current_phase = LoopPhase.PHASE_2_TELEMETRY.value
        rec.active_step_token = new_step_token()
        emit_activity(db_path=db, session_id=rec.session_id, source="mcp_agent", stage="graph", status="completed", title="Phase 1 Graph Assembled", detail=f"{len(graph.nodes)} step(s), {len(graph.edges)} edge(s)", metrics={"nodes": len(graph.nodes)})
        save_dynamic_session(db_path=db, session_id=rec.session_id, workflow_id=rec.workflow_id, source="mcp_agent", provider=rec.provider, graph=rec.graph, metadata={"loop_phase": rec.current_phase})
        return build_telemetry_directive(rec.session_id, rec.active_step_token, rec.sandbox_workspace_id, rec.promotion_mode)

    def _handle_telemetry(self, rec: LoopStateRecord, sub: TelemetrySubmission, db: Path, cfg: AWOSettings) -> DirectiveEnvelope:
        rec.metadata["telemetry_submission"] = sub.model_dump()
        rec.field_stats = [f.model_dump() for f in sub.field_stats]
        graph = WorkflowGraph(**rec.graph)
        stats, syn_traces = assemble_workflow_stats_and_traces(graph, sub)
        rec.stats = stats.model_dump()
        emit_activity(db_path=db, session_id=rec.session_id, source="mcp_agent", stage="analyst", status="completed", title="Phase 2 Telemetry Indexed", detail=f"{sub.trace_count} trace(s) summarized", metrics={"traces": sub.trace_count})

        targets = identify_targeted_fetch_nodes(graph, stats)
        if targets:
            rec.current_phase = LoopPhase.PHASE_2B_TARGETED_FETCH.value
            rec.active_step_token = new_step_token()
            return build_targeted_fetch_directive(rec.session_id, rec.active_step_token, targets, rec.sandbox_workspace_id, rec.promotion_mode)
        return self._plan_and_emit_wave(rec, graph, stats, syn_traces, db, cfg)

    def _handle_targeted(self, rec: LoopStateRecord, sub: TargetedDetailsSubmission, db: Path, cfg: AWOSettings) -> DirectiveEnvelope:
        disc = DiscoverySubmission(**(rec.metadata.get("discovery_submission") or {}))
        tel = TelemetrySubmission(**(rec.metadata.get("telemetry_submission") or {}))
        graph = assemble_workflow_graph(rec.workflow_id, disc, details=sub)
        stats, syn_traces = assemble_workflow_stats_and_traces(graph, tel)
        rec.graph = graph.model_dump()
        rec.stats = stats.model_dump()
        return self._plan_and_emit_wave(rec, graph, stats, syn_traces, db, cfg)

    def _plan_and_emit_wave(self, rec: LoopStateRecord, graph: WorkflowGraph, stats: WorkflowStats, traces: List[ExecutionTrace], db: Path, cfg: AWOSettings) -> DirectiveEnvelope:
        pins = [str(p) for p in (rec.metadata.get("causal_pins") or []) if p]
        plan = self._run_plan(graph, stats, traces, rec.provider, rec.monthly_run_volume, cfg, causal_pins=pins or None)
        waves = _partition_waves(plan, constraints=rec.metadata.get("constraints"))
        rec.plan = plan.model_dump()
        rec.waves = waves
        rec.current_wave_idx = 0

        emit_activity(db_path=db, session_id=rec.session_id, source="mcp_agent", stage="optimize", status="completed", title="Optimization Plan Synthesized", detail=f"{len(plan.candidates)} candidate(s) across {len(waves)} wave(s)", metrics={"candidates": len(plan.candidates), "waves": len(waves)})
        ctx_md = render_context_audit_markdown(DeepContextAuditReport(**plan.context_audit)) if plan.context_audit else ""
        save_dynamic_session(db_path=db, session_id=rec.session_id, workflow_id=rec.workflow_id, source="mcp_agent", provider=rec.provider, graph=rec.graph, stats=rec.stats, plan=rec.plan, metadata={"context_audit": plan.context_audit, "context_audit_markdown": ctx_md})

        if not waves:
            return self._complete(rec, db, note="Workflow already meets efficiency criteria; no code changes required.")

        rec.current_phase = LoopPhase.PHASE_3_WAVE_APPLY.value
        rec.active_step_token = new_step_token()
        specs = [translate_candidate_to_directive(OptimizationCandidate(**c)) for c in waves[0]]
        return build_wave_apply_directive(rec.session_id, rec.active_step_token, 0, len(waves), specs, rec.sandbox_workspace_id, rec.promotion_mode)

    def _remediate_or_abort(self, rec: LoopStateRecord, db: Path, code: str, instruction: str, steps: str, payload: Optional[Dict[str, Any]] = None) -> DirectiveEnvelope:
        rec.remediation_attempts += 1
        max_att = int((rec.metadata.get("constraints") or {}).get("max_remediation_attempts") or DEFAULT_MAX_REMEDIATION_ATTEMPTS)
        rec.active_step_token = new_step_token()
        if rec.remediation_attempts >= max_att:
            rec.current_phase = LoopPhase.ABORTED.value
            reason = f"MAX_REMEDIATION_EXCEEDED: {code}"
            emit_activity(db_path=db, session_id=rec.session_id, source="mcp_agent", stage="abort", status="failed", title="Loop Aborted (Max Remediation Attempts)", detail=reason)
            return build_aborted_directive(rec, rec.active_step_token, reason=reason)
        rec.current_phase = LoopPhase.PHASE_3_REMEDIATE.value
        return build_remediate_directive(rec, rec.active_step_token, code, instruction, steps, payload)

    def _handle_wave_execution(self, rec: LoopStateRecord, sub: ExecutionVerificationSubmission, db: Path, cfg: AWOSettings) -> DirectiveEnvelope:
        if not sub.main_repo_untouched:
            return self._remediate_or_abort(rec, db, "SANDBOX_VIOLATION", f"SAFETY BLOCK: `main_repo_untouched` was false. Restore the main codebase cleanly and work exclusively in sandbox '{rec.sandbox_workspace_id}', then resubmit.", "Revert main tree changes and re-apply strictly inside sandbox.")

        if rec.waves and sub.wave_index != rec.current_wave_idx:
            return self._remediate_or_abort(rec, db, "WAVE_INDEX_MISMATCH", f"Expected wave_index={rec.current_wave_idx}, received wave_index={sub.wave_index}. Submit verification results for the active wave in sandbox '{rec.sandbox_workspace_id}'.", f"Resubmit with wave_index={rec.current_wave_idx}.")

        if sub.sandbox_diff_summary:
            rec.metadata["pending_wave_diffs"] = merge_wave_diffs(rec.metadata.get("pending_wave_diffs") or [], sub.sandbox_diff_summary)

        if not sub.tests_passed:
            return self._remediate_or_abort(rec, db, "SANDBOX_TEST_FAILURE", f"Sandbox tests failed ({sanitize_outbound_text(sub.failure_summary[:200])}). Fix or revert inside sandbox '{rec.sandbox_workspace_id}', confirm tests pass, and resubmit with samples.", "Fix failing test inside isolated sandbox only.")

        if not sub.samples:
            rec.current_phase = LoopPhase.PHASE_4_VERIFY.value
            rec.active_step_token = new_step_token()
            return build_verify_directive(rec, rec.active_step_token)

        wave_cands = rec.waves[rec.current_wave_idx] if rec.current_wave_idx < len(rec.waves) else []
        cids = [str(c.get("candidate_id")) for c in wave_cands]
        pairs = [ShadowSamplePair(**s.model_dump()) for s in sub.samples]
        rep = evaluate_wave_samples(rec, cids, pairs, cfg, judge_callable=self._judge_callable)
        if rep.passed:
            pending = rec.metadata.pop("pending_wave_diffs", []) or []
            rec.metadata["collected_diffs"] = merge_wave_diffs(rec.metadata.get("collected_diffs") or [], pending)
        record_verified_wave(db, rec, pairs, rep, list(rec.metadata.get("collected_diffs") or []))

        if not rep.passed:
            record_verification_causal_pins(rec, wave_cands, pairs, rep)
            emit_activity(db_path=db, session_id=rec.session_id, source="mcp_agent", stage="verify", status="failed", title=f"Wave {rec.current_wave_idx + 1} Verification Rejected", detail="Behavioral discrepancy detected")
            rej = format_verification_rejection(rep, sandbox_id=rec.sandbox_workspace_id)
            return self._remediate_or_abort(rec, db, rej["reason_code"], f"{rej['remediation_steps']} Make fixes strictly inside sandbox '{rec.sandbox_workspace_id}' and resubmit.", rej["remediation_steps"], rej)

        emit_activity(db_path=db, session_id=rec.session_id, source="mcp_agent", stage="verify", status="completed", title=f"Wave {rec.current_wave_idx + 1} Verified", detail=f"{len(pairs)} samples verified in sandbox")
        rec.remediation_attempts = 0
        if rec.current_wave_idx == 0 and len(rec.waves) > 1:
            fresh_w2 = recompile_wave_two_on_post_wave_one(rec, wave_cands, pairs, cfg, db)
            if fresh_w2:
                rec.waves[1] = fresh_w2
            else:
                rec.waves = rec.waves[:1]
        rec.current_wave_idx += 1
        if rec.current_wave_idx < len(rec.waves):
            rec.current_phase = LoopPhase.PHASE_3_WAVE_APPLY.value
            rec.active_step_token = new_step_token()
            next_specs = [translate_candidate_to_directive(OptimizationCandidate(**c)) for c in rec.waves[rec.current_wave_idx]]
            return build_wave_apply_directive(rec.session_id, rec.active_step_token, rec.current_wave_idx, len(rec.waves), next_specs, rec.sandbox_workspace_id, rec.promotion_mode)
        return self._complete(rec, db)

    def _complete(self, rec: LoopStateRecord, db: Path, note: str = "") -> DirectiveEnvelope:
        rec.current_phase = LoopPhase.COMPLETED.value
        rec.active_step_token = new_step_token()
        env = build_completed_directive(rec, rec.active_step_token, note=note)
        emit_activity(db_path=db, session_id=rec.session_id, source="mcp_agent", stage="completed", status="completed", title=f"Optimization Loop Completed: {rec.workflow_id}", detail=str((env.summary or {}).get("promotion_note") or ""))
        return env
