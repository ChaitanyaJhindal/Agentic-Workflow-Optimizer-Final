"""
Enterprise AWO v2.1 Control Plane Routes (`/api/v2/*`):
Exposes universal Drop-Anything upload/analysis, Trace Data-Analyst queries, external
Agent SKILL.md + MCP configs, 4-Tier Verification Gate, GitHub PR Linter, live
OpenAI-compatible Optimization Proxy, and SQLite WAL Activity Stream.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, Field

from api.services.dynamic_workplace_service import build_dynamic_workplace_bundle, build_session_summary
from api.services.enterprise_service import (
    build_skill_and_mcp_bundle,
    extract_uploaded_files,
    handle_embedded_proxy_completion,
    infer_workflow_id_from_files,
    require_enterprise_api_key,
)
from awo.analyst.trace_analyst import TraceAnalyst
from awo.billing.savings_ledger import SavingsLedger
from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.config import AWOSettings, mask_secret
from awo.drop_in import AWOOptimizer, _looks_like_trace_json
from awo.engine.activity_log import ActivityLog, emit_activity
from awo.engine.session_store import SessionStore, attach_verification_to_session, save_dynamic_session
from awo.evaluation.gate import VerificationGate
from awo.gateway.proxy import ChatCompletionRequest
from awo.indexing.trace_index import TraceIndex
from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ingestion.generic_traces import synthesize_graph_from_traces
from awo.ingestion.runtime_collector import ingest_traces
from awo.integrations.github_app.pr_linter import PRLinter
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.providers.base import MODEL_PRICING_CATALOG
from awo.providers.cache import TwoTierSemanticCache
from awo.sandbox.shadow_runner import ShadowSamplePair

router = APIRouter(prefix="/api/v2", tags=["enterprise-awo-v2"])
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent.parent
_PROTECTED = [Depends(require_enterprise_api_key)]


class SourceFileInput(BaseModel):
    file_path: str
    content: str


class EnterpriseScanRequest(BaseModel):
    workflow_id: Optional[str] = None
    repo_path: Optional[str] = None
    source_files: Optional[List[SourceFileInput]] = None


class EnterpriseOptimizeRequest(BaseModel):
    workflow_id: Optional[str] = None
    repo_path: Optional[str] = None
    source_files: Optional[List[SourceFileInput]] = None
    traces_path: Optional[str] = None
    provider: Optional[Literal["groq", "openrouter", "gemini"]] = None
    monthly_run_volume: int = Field(default=100_000, ge=1, le=100_000_000)


class EnterpriseDropRequest(BaseModel):
    workflow_id: Optional[str] = None
    repo_path: Optional[str] = None
    traces_path: Optional[str] = None
    source_files: Optional[List[SourceFileInput]] = None
    provider: Optional[Literal["groq", "openrouter", "gemini"]] = None
    monthly_run_volume: int = Field(default=100_000, ge=1, le=100_000_000)
    question: Optional[str] = None


class EnterpriseQueryRequest(BaseModel):
    workflow_id: Optional[str] = None
    repo_path: Optional[str] = None
    traces_path: Optional[str] = None
    source_files: Optional[List[SourceFileInput]] = None
    recipe: str = "cost_pareto"
    question: Optional[str] = None


class EnterpriseVerifyRequest(BaseModel):
    workflow_id: str = "dropped_workflow"
    candidate_ids: List[str] = Field(default_factory=list)
    samples: List[Dict[str, Any]] = Field(default_factory=list)


class EnterprisePrLintRequest(BaseModel):
    workflow_id: Optional[str] = None
    repo_path: Optional[str] = None
    source_files: Optional[List[SourceFileInput]] = None
    provider: Optional[Literal["groq", "openrouter", "gemini"]] = None
    monthly_run_volume: int = Field(default=100_000, ge=1, le=100_000_000)


class SessionApproveScopeRequest(BaseModel):
    selected_candidate_ids: List[str] = Field(default_factory=list)
    risk_acknowledged_candidate_ids: List[str] = Field(default_factory=list)


def _resolve_safe_workspace_path(raw_path: str, request: Request) -> Path:
    """Resolve user path strictly within allowed workspace roots (blocks path traversal)."""
    if not raw_path or ".." in Path(raw_path).parts:
        raise HTTPException(status_code=400, detail="Invalid path: parent directory traversal not permitted.")

    art_svc = getattr(request.app.state, "artifact_service", None)
    roots = [r.resolve() for r in [_REPO_ROOT, getattr(art_svc, "project_root", None)] if r is not None]

    candidate = Path(raw_path)
    resolved = candidate.resolve() if candidate.is_absolute() else (roots[0] / candidate).resolve()
    for base in roots:
        try:
            resolved.relative_to(base)
            if resolved.exists():
                return resolved
        except ValueError:
            continue
    if len(roots) > 1 and not candidate.is_absolute():
        alt = (roots[1] / candidate).resolve()
        try:
            alt.relative_to(roots[1])
            if alt.exists():
                return alt
        except ValueError:
            pass
    raise HTTPException(status_code=400, detail="Path is outside allowed workspace roots or does not exist.")


def _get_settings(request: Request) -> AWOSettings:
    art_svc = getattr(request.app.state, "artifact_service", None)
    if getattr(request.app.state, "explicit_project_root", False) and art_svc is not None:
        return AWOSettings.from_env(storage_dir=Path(art_svc.project_root) / ".awo_data")
    return AWOSettings.from_env()


def _default_provider(cfg: AWOSettings) -> str:
    if cfg.llm_provider in ("gemini", "openrouter"):
        return cfg.llm_provider
    if cfg.llm_provider == "auto":
        return "gemini" if cfg.masked_summary()["gemini_configured"] else "openrouter"
    return "groq"


def _materialize_temp_sources(temp_dir: str, files: List[SourceFileInput]) -> Path:
    root = Path(temp_dir)
    for sf in files:
        rel = Path(sf.file_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise HTTPException(status_code=400, detail=f"Unsafe file_path '{sf.file_path}'.")
        dest = (root / rel).resolve()
        dest.relative_to(root.resolve())
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(sf.content, encoding="utf-8")
    return root


def _get_proxy_components(request: Request, cfg: AWOSettings) -> tuple[TwoTierSemanticCache, SavingsLedger, Path]:
    db_path = cfg.resolved_db_path()
    cache = getattr(request.app.state, "v2_proxy_cache", None)
    ledger = getattr(request.app.state, "v2_proxy_ledger", None)
    cur_db = getattr(request.app.state, "v2_proxy_db", None)
    if cache is None or ledger is None or cur_db != db_path:
        cache = TwoTierSemanticCache(db_path=db_path, ttl_seconds=cfg.cache_ttl_seconds, semantic_threshold=cfg.semantic_cache_threshold)
        ledger = SavingsLedger(db_path=db_path)
        request.app.state.v2_proxy_cache = cache
        request.app.state.v2_proxy_ledger = ledger
        request.app.state.v2_proxy_db = db_path
    return cache, ledger, db_path


@router.get("/health")
def enterprise_health(request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    summary = cfg.masked_summary()
    return {
        "status": "ok",
        "service": "awo-enterprise-v2",
        "active_provider": summary["llm_provider"],
        "groq_key_count": summary["groq_key_count"],
        "openrouter_configured": summary["openrouter_configured"],
        "gemini_configured": summary["gemini_configured"],
    }


@router.get("/pool", dependencies=_PROTECTED)
def enterprise_pool_health(request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    summary = cfg.masked_summary()
    slots = [
        {"slot_id": f"groq_slot_{idx + 1:02d}", "env_name": env_name, "masked_key": mask_secret(secret), "state": "healthy"}
        for idx, (env_name, secret) in enumerate(cfg.groq_key_entries())
    ]
    return {
        "active_provider": summary["llm_provider"],
        "groq_pool": {
            "provider": "groq",
            "total_slots": len(slots),
            "healthy_slots": len(slots),
            "cooling_slots": 0,
            "tpd_exhausted_slots": 0,
            "auth_failed_slots": 0,
            "slots": slots,
        },
        "gemini": {
            "configured": summary["gemini_configured"],
            "masked_key": summary["gemini_key_masked"],
            "base_url": cfg.gemini_base_url,
            "default_model": cfg.default_gemini_model,
        },
        "openrouter": {
            "configured": summary["openrouter_configured"],
            "masked_key": summary["openrouter_key_masked"],
            "base_url": cfg.openrouter_base_url,
            "default_model": cfg.default_openrouter_model,
        },
    }


@router.get("/activity", dependencies=_PROTECTED)
def enterprise_activity(
    request: Request,
    limit: int = 50,
    since_id: int = 0,
    session_id: Optional[str] = None,
    source: Optional[str] = None,
) -> Dict[str, Any]:
    cfg = _get_settings(request)
    log = ActivityLog(cfg.resolved_db_path())
    try:
        return {"events": log.recent(limit=limit, since_id=since_id, session_id=session_id, source=source)}
    finally:
        log.close()


@router.get("/skill", dependencies=_PROTECTED)
def enterprise_skill_bundle(request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    pub = cfg.awo_public_url.strip() or str(request.base_url).rstrip("/")
    return build_skill_and_mcp_bundle(_REPO_ROOT, public_url=pub)


@router.get("/sessions", dependencies=_PROTECTED)
def enterprise_list_sessions(request: Request, limit: int = 30) -> List[Dict[str, Any]]:
    """List analyzed dynamic workflow sessions newest-first (replaces static benchmark datasets)."""
    cfg = _get_settings(request)
    store = SessionStore(cfg.resolved_db_path())
    try:
        return [build_session_summary(s) for s in store.list_sessions(limit=limit)]
    finally:
        store.close()


@router.get("/sessions/latest", dependencies=_PROTECTED)
def enterprise_latest_session(request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    store = SessionStore(cfg.resolved_db_path())
    try:
        latest = store.get_latest()
        return {"session": build_dynamic_workplace_bundle(latest) if latest else None}
    finally:
        store.close()


@router.get("/sessions/{session_id}", dependencies=_PROTECTED)
def enterprise_get_session(session_id: str, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    store = SessionStore(cfg.resolved_db_path())
    try:
        rec = store.get_session(session_id)
        if rec is None:
            raise HTTPException(status_code=404, detail=f"Dynamic session '{session_id}' not found.")
        return build_dynamic_workplace_bundle(rec)
    finally:
        store.close()


@router.post("/sessions/{session_id}/approve", dependencies=_PROTECTED)
def enterprise_approve_session_scope(
    session_id: str,
    payload: SessionApproveScopeRequest,
    request: Request,
) -> Dict[str, Any]:
    cfg = _get_settings(request)
    db_path = cfg.resolved_db_path()
    store = SessionStore(db_path)
    try:
        updated = store.update_approved_candidates(session_id, payload.selected_candidate_ids)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Dynamic session '{session_id}' not found.")
        bundle = build_dynamic_workplace_bundle(updated)
    finally:
        store.close()
    emit_activity(
        db_path=db_path,
        session_id=updated["session_id"],
        source=updated.get("source", "drop_ui"),
        stage="session_updated",
        status="completed",
        title=f"Approved scope ({len(payload.selected_candidate_ids)} candidates)",
        detail=updated["workflow_name"],
        metrics={"session_id": updated["session_id"], "workflow_id": updated["workflow_id"], "source": updated.get("source", "drop_ui")},
    )
    return bundle


@router.delete("/sessions/{session_id}", dependencies=_PROTECTED)
def enterprise_delete_session(session_id: str, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    db_path = cfg.resolved_db_path()
    store = SessionStore(db_path)
    try:
        deleted = store.delete_session(session_id)
    finally:
        store.close()
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Dynamic session '{session_id}' not found.")
    emit_activity(
        db_path=db_path,
        session_id=session_id,
        source="drop_ui",
        stage="session_deleted",
        status="completed",
        title=f"Removed session {session_id}",
        metrics={"session_id": session_id},
    )
    return {"deleted": True, "session_id": session_id}


@router.post("/scan", dependencies=_PROTECTED)
def enterprise_scan(payload: EnterpriseScanRequest, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    act_db = cfg.resolved_db_path()
    if payload.source_files:
        with tempfile.TemporaryDirectory(prefix="awo_upload_") as td:
            root = _materialize_temp_sources(td, payload.source_files)
            wf_id = payload.workflow_id or infer_workflow_id_from_files({sf.file_path: sf.content for sf in payload.source_files})
            graph_d = PolyglotCodeAnalyzer().analyze_path(root, workflow_id=wf_id).model_dump()
            save_dynamic_session(db_path=act_db, workflow_id=wf_id, source="drop_ui", graph=graph_d)
            return graph_d
    if payload.repo_path:
        target = _resolve_safe_workspace_path(payload.repo_path, request)
        graph_d = PolyglotCodeAnalyzer().analyze_path(target, workflow_id=payload.workflow_id).model_dump()
        save_dynamic_session(db_path=act_db, workflow_id=graph_d["workflow_id"], source="drop_ui", graph=graph_d)
        return graph_d
    raise HTTPException(status_code=400, detail="Provide either 'repo_path' or 'source_files'.")


@router.post("/optimize", dependencies=_PROTECTED)
def enterprise_optimize(payload: EnterpriseOptimizeRequest, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    act_db = cfg.resolved_db_path()
    eff_prov = payload.provider or _default_provider(cfg)
    if payload.source_files:
        with tempfile.TemporaryDirectory(prefix="awo_opt_") as td:
            root = _materialize_temp_sources(td, payload.source_files)
            wf_id = payload.workflow_id or infer_workflow_id_from_files({sf.file_path: sf.content for sf in payload.source_files})
            graph = PolyglotCodeAnalyzer().analyze_path(root, workflow_id=wf_id)
            stats = correlate_static_and_runtime(graph, [])
            plan = OptimizationOrchestrator().build_plan(graph, stats, [], provider=eff_prov, monthly_run_volume=payload.monthly_run_volume)
            specs = [sp for c in plan.candidates for sp in c.codemod_specs]
            cms = apply_codemods_to_repo(root, specs)
            pr_rep = PRLinter().lint_repo(root, workflow_id=wf_id, provider=eff_prov, monthly_run_volume=payload.monthly_run_volume)
            diffs = [{"file_path": cm.file_path, "modified": cm.modified, "unified_diff": cm.unified_diff} for cm in cms if cm.modified]
            g_d, s_d, p_d = graph.model_dump(), stats.model_dump(), plan.model_dump()
            save_dynamic_session(db_path=act_db, workflow_id=wf_id, source="drop_ui", provider=eff_prov, graph=g_d, stats=s_d, plan=p_d, diffs=diffs, pr_markdown=pr_rep.markdown_comment)
            return {"graph": g_d, "stats": s_d, "plan": p_d, "diffs": diffs, "pr_markdown": pr_rep.markdown_comment}

    if payload.repo_path:
        target = _resolve_safe_workspace_path(payload.repo_path, request)
        traces = ingest_traces(_resolve_safe_workspace_path(payload.traces_path, request), workflow_id=payload.workflow_id) if payload.traces_path else []
        graph = PolyglotCodeAnalyzer().analyze_path(target, workflow_id=payload.workflow_id)
        if not graph.nodes and traces:
            graph = synthesize_graph_from_traces(traces, workflow_id=payload.workflow_id or graph.workflow_id)
        stats = correlate_static_and_runtime(graph, traces)
        plan = OptimizationOrchestrator().build_plan(graph, stats, traces, provider=eff_prov, monthly_run_volume=payload.monthly_run_volume)
        specs = [sp for c in plan.candidates for sp in c.codemod_specs]
        cms = apply_codemods_to_repo(target, specs)
        pr_rep = PRLinter().lint_repo(target, traces=traces, provider=eff_prov, monthly_run_volume=payload.monthly_run_volume)
        diffs = [{"file_path": cm.file_path, "modified": cm.modified, "unified_diff": cm.unified_diff} for cm in cms if cm.modified]
        g_d, s_d, p_d = graph.model_dump(), stats.model_dump(), plan.model_dump()
        save_dynamic_session(db_path=act_db, workflow_id=graph.workflow_id, source="drop_ui", provider=eff_prov, graph=g_d, stats=s_d, plan=p_d, diffs=diffs, pr_markdown=pr_rep.markdown_comment)
        return {"graph": g_d, "stats": s_d, "plan": p_d, "diffs": diffs, "pr_markdown": pr_rep.markdown_comment}

    raise HTTPException(status_code=400, detail="Provide either 'repo_path' or 'source_files'.")


@router.post("/drop", dependencies=_PROTECTED)
async def enterprise_drop_optimize(payload: EnterpriseDropRequest, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    eff_prov = payload.provider or _default_provider(cfg)
    act_db = cfg.resolved_db_path()
    opt = AWOOptimizer(settings=cfg)
    if payload.source_files:
        files_map: Dict[str, str] = {}
        for sf in payload.source_files:
            rel = Path(sf.file_path)
            if rel.is_absolute() or ".." in rel.parts:
                raise HTTPException(status_code=400, detail=f"Unsafe file_path '{sf.file_path}'.")
            files_map[sf.file_path] = sf.content
        inferred_wf = payload.workflow_id or infer_workflow_id_from_files(files_map)
        return await opt.optimize_async(
            files_map,
            workflow_id=inferred_wf,
            provider=eff_prov,
            monthly_run_volume=payload.monthly_run_volume,
            question=payload.question,
            source="drop_ui",
            activity_db_path=act_db,
        )
    target = _resolve_safe_workspace_path(payload.repo_path, request) if payload.repo_path else None
    traces = _resolve_safe_workspace_path(payload.traces_path, request) if payload.traces_path else None
    if target is None and traces is None:
        raise HTTPException(status_code=400, detail="Provide 'source_files', 'repo_path', or 'traces_path'.")
    return await opt.optimize_async(
        target or traces,
        traces=traces if target is not None else None,
        workflow_id=payload.workflow_id,
        provider=eff_prov,
        monthly_run_volume=payload.monthly_run_volume,
        question=payload.question,
        source="drop_ui",
        activity_db_path=act_db,
    )


@router.post("/drop/upload", dependencies=_PROTECTED)
async def enterprise_drop_upload(
    request: Request,
    files: List[UploadFile] = File(...),
    workflow_id: Optional[str] = Form(default=None),
    provider: Optional[Literal["groq", "openrouter", "gemini"]] = Form(default=None),
    monthly_run_volume: int = Form(default=100_000),
    question: Optional[str] = Form(default=None),
) -> Dict[str, Any]:
    cfg = _get_settings(request)
    eff_prov = provider or _default_provider(cfg)
    files_map, manifest = await extract_uploaded_files(files)
    inferred_wf = workflow_id or infer_workflow_id_from_files(files_map, [f.filename or "" for f in files])
    res = await AWOOptimizer(settings=cfg).optimize_async(
        files_map,
        workflow_id=inferred_wf,
        provider=eff_prov,
        monthly_run_volume=max(1, monthly_run_volume),
        question=question or None,
        source="drop_ui",
        activity_db_path=cfg.resolved_db_path(),
    )
    res["uploaded_files"] = manifest
    return res


@router.post("/query", dependencies=_PROTECTED)
async def enterprise_query_traces(payload: EnterpriseQueryRequest, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    act_db = cfg.resolved_db_path()
    with tempfile.TemporaryDirectory(prefix="awo_q_") as td:
        if payload.source_files:
            tmp_root = _materialize_temp_sources(td, payload.source_files)
            graph = PolyglotCodeAnalyzer().analyze_path(tmp_root, workflow_id=payload.workflow_id or "uploaded_bundle")
            traces = []
            for p in sorted(tmp_root.rglob("*")):
                if p.is_file() and (p.suffix.lower() in (".csv", ".jsonl", ".ndjson") or _looks_like_trace_json(p)):
                    traces.extend(ingest_traces(p, workflow_id=graph.workflow_id))
            if not graph.nodes and traces:
                graph = synthesize_graph_from_traces(traces, workflow_id=graph.workflow_id)
        else:
            target = _resolve_safe_workspace_path(payload.repo_path, request) if payload.repo_path else None
            traces_p = _resolve_safe_workspace_path(payload.traces_path, request) if payload.traces_path else None
            if target is None and traces_p is None:
                raise HTTPException(status_code=400, detail="Provide 'source_files', 'repo_path', or 'traces_path'.")
            graph = PolyglotCodeAnalyzer().analyze_path(target, workflow_id=payload.workflow_id) if target else None
            wf_guess = payload.workflow_id or (graph.workflow_id if graph else None)
            traces = ingest_traces(traces_p, workflow_id=wf_guess) if traces_p else []
            if graph is None:
                graph = synthesize_graph_from_traces(traces, workflow_id=wf_guess)

        idx = TraceIndex()
        try:
            idx.index_workflow(graph, traces)
            analyst = TraceAnalyst(idx, graph.workflow_id)
            out = await analyst.ask(payload.question, provider=None) if payload.question else analyst.run_recipe(payload.recipe)
            emit_activity(db_path=act_db, session_id=graph.workflow_id, source="drop_ui", stage="analyst", status="completed", title=f"Trace Analyst ({'Q&A' if payload.question else payload.recipe})", detail=payload.question or payload.recipe, metrics={"rows": len(out.get("rows", []))})
            return out
        finally:
            idx.close()


@router.post("/verify", dependencies=_PROTECTED)
def enterprise_verify_gate(payload: EnterpriseVerifyRequest, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    act_db = cfg.resolved_db_path()
    pairs = [
        ShadowSamplePair(
            sample_id=str(s.get("sample_id") or f"s_{i}"),
            node_id=str(s.get("node_id") or "workflow_node"),
            baseline_output=s.get("baseline_output"),
            optimized_output=s.get("optimized_output"),
            baseline_latency_ms=float(s.get("baseline_latency_ms") or 0.0),
            optimized_latency_ms=float(s.get("optimized_latency_ms") or 0.0),
            baseline_tokens=int(s.get("baseline_tokens") or 0),
            optimized_tokens=int(s.get("optimized_tokens") or 0),
            baseline_cost_usd=float(s.get("baseline_cost_usd") or 0.0),
            optimized_cost_usd=float(s.get("optimized_cost_usd") or 0.0),
        )
        for i, s in enumerate(payload.samples)
    ]
    rep = VerificationGate().evaluate(payload.workflow_id, payload.candidate_ids or ["candidate_1"], pairs)
    emit_activity(
        db_path=act_db,
        session_id=f"verify_{uuid.uuid4().hex[:8]}",
        source="mcp_agent",
        stage="verify",
        status="completed" if rep.passed else "failed",
        title=f"4-Tier Equivalence Gate {'PASSED' if rep.passed else 'REJECTED'}",
        detail=(rep.failures[0] if rep.failures else f"samples={rep.sample_count} flips={rep.tier1_decision_flips}"),
        metrics={"passed": rep.passed, "tier1_flips": rep.tier1_decision_flips, "tier1_score": rep.tier1_structural_decision_score},
    )
    attach_verification_to_session(db_path=act_db, workflow_id=payload.workflow_id, verification=rep.model_dump(), source="mcp_agent")
    return rep.model_dump()


@router.post("/pr-lint", dependencies=_PROTECTED)
def enterprise_pr_lint(payload: EnterprisePrLintRequest, request: Request) -> Dict[str, Any]:
    cfg = _get_settings(request)
    eff_prov = payload.provider or _default_provider(cfg)
    act_db = cfg.resolved_db_path()
    if payload.source_files:
        pr_wf = payload.workflow_id or infer_workflow_id_from_files({sf.file_path: sf.content for sf in payload.source_files})
        with tempfile.TemporaryDirectory(prefix="awo_pr_") as td:
            root = _materialize_temp_sources(td, payload.source_files)
            rep = PRLinter().lint_repo(root, workflow_id=pr_wf, provider=eff_prov, monthly_run_volume=payload.monthly_run_volume)
    elif payload.repo_path:
        target = _resolve_safe_workspace_path(payload.repo_path, request)
        rep = PRLinter().lint_repo(target, workflow_id=payload.workflow_id, provider=eff_prov, monthly_run_volume=payload.monthly_run_volume)
    else:
        raise HTTPException(status_code=400, detail="Provide either 'repo_path' or 'source_files'.")

    findings = [
        {
            "candidate_id": c.candidate_id,
            "dimension": c.dimension,
            "target_nodes": c.target_nodes,
            "title": c.title,
            "risk_level": c.risk_level,
            "estimated_cost_reduction_pct": c.estimated_cost_reduction_pct,
            "estimated_savings_usd_per_1k_runs": c.estimated_savings_usd_per_1k_runs,
        }
        for c in rep.plan.candidates
    ]
    passed = not any(c.risk_level == "high" for c in rep.plan.candidates)
    pr_sid = f"pr_{uuid.uuid4().hex[:8]}"
    pr_wf = payload.workflow_id or (infer_workflow_id_from_files({sf.file_path: sf.content for sf in payload.source_files}) if payload.source_files else rep.workflow_id)
    emit_activity(
        db_path=act_db,
        session_id=pr_sid,
        source="github_pr",
        stage="pr_lint",
        status="completed",
        title=f"GitHub PR Linter ({rep.nodes_scanned} nodes)",
        detail=f"{len(findings)} finding(s), est ${rep.estimated_monthly_savings_usd:.2f}/mo",
        metrics={"nodes": rep.nodes_scanned, "findings": len(findings), "monthly_savings_usd": round(rep.estimated_monthly_savings_usd, 2)},
    )
    save_dynamic_session(
        db_path=act_db,
        session_id=pr_sid,
        workflow_id=pr_wf,
        source="github_pr",
        provider=eff_prov,
        graph=rep.graph.model_dump() if rep.graph else None,
        stats=rep.stats.model_dump() if rep.stats else None,
        plan=rep.plan.model_dump(),
        pr_markdown=rep.markdown_comment,
    )
    return {
        "session_id": pr_sid,
        "workflow_id": pr_wf,
        "nodes_scanned": rep.nodes_scanned,
        "frameworks_detected": rep.frameworks_detected,
        "projected_monthly_savings_usd": rep.estimated_monthly_savings_usd,
        "passed": passed,
        "findings": findings,
        "markdown_comment": rep.markdown_comment,
    }


@router.get("/proxy/v1/models", dependencies=_PROTECTED)
def enterprise_proxy_models() -> Dict[str, Any]:
    return {
        "object": "list",
        "data": [
            {"id": m.model_id, "object": "model", "owned_by": m.provider, "context_window": m.context_window}
            for m in MODEL_PRICING_CATALOG.values()
        ],
    }


@router.get("/proxy/stats", dependencies=_PROTECTED)
def enterprise_proxy_stats(request: Request, tenant_id: Optional[str] = None) -> Dict[str, Any]:
    cfg = _get_settings(request)
    cache, ledger, _ = _get_proxy_components(request, cfg)
    return {"cache": cache.stats(), "savings": ledger.tenant_summary(tenant_id=tenant_id), "provider_mode": cfg.llm_provider}


@router.post("/proxy/v1/chat/completions", dependencies=_PROTECTED)
async def enterprise_proxy_completions(
    payload: ChatCompletionRequest,
    request: Request,
    response: Response,
    x_awo_tenant: str = Header(default="default"),
    x_awo_workflow: str = Header(default="proxy_playground"),
    x_awo_policy: str = Header(default="balanced"),
    x_awo_simulate: str = Header(default="false"),
    x_awo_agent: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    if payload.stream:
        raise HTTPException(status_code=400, detail="Streaming SSE not enabled in synchronous JSON proxy mode.")
    cfg = _get_settings(request)
    cache, ledger, db_path = _get_proxy_components(request, cfg)
    simulate = x_awo_simulate.strip().lower() in ("1", "true", "yes")
    body, hdrs = await handle_embedded_proxy_completion(
        payload,
        settings=cfg,
        cache=cache,
        ledger=ledger,
        db_path=db_path,
        tenant_id=x_awo_tenant,
        workflow_id=x_awo_workflow,
        policy=x_awo_policy,
        simulate=simulate,
        agent_id=x_awo_agent,
    )
    for k, v in hdrs.items():
        response.headers[k] = v
    return body


@router.get("/savings", dependencies=_PROTECTED)
def enterprise_savings(request: Request, tenant_id: str = "default", gain_share_pct: float = 20.0) -> Dict[str, Any]:
    cfg = _get_settings(request)
    ledger = SavingsLedger(cfg.resolved_db_path())
    try:
        return {"summary": ledger.tenant_summary(tenant_id=tenant_id), "invoice": ledger.generate_gain_share_invoice(tenant_id, gain_share_pct=gain_share_pct)}
    finally:
        ledger.close()
