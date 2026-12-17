"""
Framework-Agnostic AWO MCP Server (`mcp.server.mcpserver.MCPServer`):
Progressive disclosure + zero-raw-trace Data Analyst (`awo_query_traces`) + universal
drop-anything entrypoint (`awo_optimize_anything`) supporting both local paths and remote inline
`source_files` payloads for hosted HTTPS MCP agents.
"""

from __future__ import annotations

import asyncio
import json
import os
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Union

from mcp.server.mcpserver import MCPServer

from awo.analyst.trace_analyst import TraceAnalyst
from awo.billing.savings_ledger import SavingsLedger
from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.config import AWOSettings, run_coro_safely
from awo.drop_in import _is_safe_rel_path, optimize_anything
from awo.engine.activity_log import emit_activity
from awo.tracing import TraceKey, record_trace
from awo.engine.session_store import attach_verification_to_session, compact_traces_for_session, save_dynamic_session
from awo.evaluation.gate import VerificationGate
from awo.indexing.budget_packer import minified_json
from awo.indexing.trace_index import TraceIndex
from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ingestion.generic_traces import synthesize_graph_from_traces
from awo.ingestion.runtime_collector import ingest_traces
from awo.ir.models import WorkflowGraph
from awo.mcp.loop_tools import register_instructor_loop_tools
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.sandbox.shadow_runner import ShadowSamplePair


def _coerce_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        return json.loads(s) if s else None
    return val


@contextmanager
def _resolve_repo_or_inline(repo_path: Optional[str], source_files: Optional[Dict[str, str]] = None) -> Iterator[Path]:
    if source_files:
        with tempfile.TemporaryDirectory(prefix="awo_mcp_src_") as td:
            root = Path(td)
            for rel_s, content in source_files.items():
                dest = (root / _is_safe_rel_path(rel_s)).resolve()
                dest.relative_to(root.resolve())
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(str(content), encoding="utf-8")
            yield root
            return
    if not repo_path:
        raise ValueError("Provide either 'repo_path' or 'source_files'.")
    yield Path(repo_path)


def _compact_graph_dict(
    graph: WorkflowGraph,
    *,
    summary_only: bool = True,
    node_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    data = graph.model_dump()
    target_set = set(node_ids) if node_ids else None
    if summary_only:
        compact_nodes: List[Dict[str, Any]] = []
        for n in data.get("nodes") or []:
            nid = n.get("node_id")
            if target_set and nid not in target_set:
                continue
            p = n.get("prompt") or {}
            compact_nodes.append({
                "node_id": nid,
                "label": n.get("label"),
                "framework": n.get("framework"),
                "kind": n.get("kind"),
                "model": n.get("model"),
                "prompt_summary": {
                    "estimated_prompt_tokens": p.get("estimated_prompt_tokens", 0),
                    "static_prefix_chars": p.get("static_prefix_chars", 0),
                    "dynamic_slot_names": p.get("dynamic_slot_names", []),
                } if target_set is None else p,
                "input_fields": n.get("input_fields", []),
                "output_fields": n.get("output_fields", []),
                "source_file": n.get("source_file"),
                "start_line": n.get("start_line"),
                "is_validation_gate": n.get("is_validation_gate", False),
            })
        data["nodes"] = compact_nodes
    return data


def tool_awo_scan_repo(
    repo_path: Optional[str] = None,
    workflow_id: Optional[str] = None,
    *,
    summary_only: bool = True,
    node_ids: Optional[List[str]] = None,
    source_files: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    sid = f"mcp_{uuid.uuid4().hex[:8]}"
    label = "inline_bundle" if source_files else Path(repo_path or ".").name
    emit_activity(session_id=sid, source="mcp_agent", stage="graph", status="started", title="MCP: awo_scan_repo", detail=label)
    with _resolve_repo_or_inline(repo_path, source_files) as root:
        graph = PolyglotCodeAnalyzer().analyze_path(root, workflow_id=workflow_id)
    emit_activity(session_id=sid, source="mcp_agent", stage="graph", status="completed", title="MCP: awo_scan_repo completed", detail=f"{len(graph.nodes)} nodes", metrics={"nodes": len(graph.nodes)})
    save_dynamic_session(session_id=sid, workflow_id=graph.workflow_id, source="mcp_agent", graph=graph.model_dump())
    record_trace(trace_key=TraceKey.MCP_LEGACY_TOOL, session_id=sid, workflow_name=graph.workflow_id, caller="awo_scan_repo", status="ok", title="MCP: awo_scan_repo", output_data={"nodes": len(graph.nodes)})
    return _compact_graph_dict(graph, summary_only=summary_only, node_ids=node_ids)


def tool_awo_analyze_traces(
    repo_path: str,
    traces_path: Optional[str] = None,
    workflow_id: Optional[str] = None,
    *,
    summary_only: bool = True,
    node_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    graph = PolyglotCodeAnalyzer().analyze_path(repo_path, workflow_id=workflow_id)
    traces = ingest_traces(traces_path, workflow_id=graph.workflow_id) if traces_path else []
    if not graph.nodes and traces:
        graph = synthesize_graph_from_traces(traces, workflow_id=workflow_id or graph.workflow_id)
    stats = correlate_static_and_runtime(graph, traces)
    save_dynamic_session(workflow_id=graph.workflow_id, source="mcp_agent", graph=graph.model_dump(), stats=stats.model_dump(), traces=compact_traces_for_session(traces))
    return {"graph": _compact_graph_dict(graph, summary_only=summary_only, node_ids=node_ids), "stats": stats.model_dump()}


def tool_awo_query_traces(
    repo_path: Optional[str] = None,
    traces_path: Optional[str] = None,
    *,
    workflow_id: Optional[str] = None,
    recipe: str = "cost_pareto",
    question: Optional[str] = None,
    top_k: int = 12,
    source_files: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Index code + traces into SQLite and execute zero-raw-trace Data Analyst recipes."""
    if source_files:
        with _resolve_repo_or_inline(None, source_files) as root:
            graph = PolyglotCodeAnalyzer().analyze_path(root, workflow_id=workflow_id or "inline_bundle")
            traces = ingest_traces(root, workflow_id=graph.workflow_id)
            if not graph.nodes and traces:
                graph = synthesize_graph_from_traces(traces, workflow_id=graph.workflow_id)
    else:
        graph = PolyglotCodeAnalyzer().analyze_path(repo_path, workflow_id=workflow_id) if repo_path else None
        wf_guess = workflow_id or (graph.workflow_id if graph else None)
        traces = ingest_traces(traces_path, workflow_id=wf_guess) if traces_path else []
        if graph is None:
            graph = synthesize_graph_from_traces(traces, workflow_id=wf_guess)
        elif not graph.nodes and traces:
            graph = synthesize_graph_from_traces(traces, workflow_id=graph.workflow_id)

    sid = f"mcp_{uuid.uuid4().hex[:8]}"
    emit_activity(session_id=sid, source="mcp_agent", stage="analyst", status="started", title=f"MCP: awo_query_traces ({recipe})", detail=workflow_id or "auto")
    idx = TraceIndex()
    try:
        counts = idx.index_workflow(graph, traces)
        analyst = TraceAnalyst(idx, graph.workflow_id)
        if question:
            res = run_coro_safely(analyst.ask(question, provider=None))
            emit_activity(session_id=sid, source="mcp_agent", stage="analyst", status="completed", title="MCP: awo_query_traces Q&A completed", detail=question[:80], metrics=counts)
            record_trace(trace_key=TraceKey.MCP_LEGACY_TOOL, session_id=sid, workflow_name=graph.workflow_id, caller="awo_query_traces", status="ok", title="MCP: awo_query_traces Q&A", input_data={"question": question[:200]}, output_data=counts)
            return {"workflow_id": graph.workflow_id, "index_counts": counts, "schema_profile": idx.schema_and_profile(graph.workflow_id), **res}
        res = analyst.run_recipe(recipe, top_k=top_k)
        emit_activity(session_id=sid, source="mcp_agent", stage="analyst", status="completed", title=f"MCP: awo_query_traces ({recipe}) completed", detail=f"{len(res.get('rows', []))} rows", metrics=counts)
        record_trace(trace_key=TraceKey.MCP_LEGACY_TOOL, session_id=sid, workflow_name=graph.workflow_id, caller="awo_query_traces", status="ok", title=f"MCP: awo_query_traces ({recipe})", input_data={"recipe": recipe}, output_data={"rows": len(res.get("rows", [])), **counts})
        return {"workflow_id": graph.workflow_id, "index_counts": counts, "schema_profile": idx.schema_and_profile(graph.workflow_id), **res}
    finally:
        idx.close()


def tool_awo_optimize_anything(
    target_path: Optional[str] = None,
    traces_path: Optional[str] = None,
    workflow_id: Optional[str] = None,
    provider: Optional[str] = None,
    monthly_run_volume: int = 100_000,
    question: Optional[str] = None,
    source_files: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    """Drop-anything optimizer accepting repo path, inline `{file_path: content}`, or traces."""
    return optimize_anything(
        source_files if source_files else target_path,
        traces=traces_path,
        workflow_id=workflow_id or ("inline_bundle" if source_files else None),
        provider=provider,
        monthly_run_volume=monthly_run_volume,
        question=question,
        source="mcp_agent",
    )


def tool_awo_propose_optimizations(
    repo_path: str,
    traces_path: Optional[str] = None,
    provider: Optional[str] = None,
    monthly_run_volume: int = 100_000,
) -> Dict[str, Any]:
    sid = f"mcp_{uuid.uuid4().hex[:8]}"
    eff_prov = provider or AWOSettings.from_env().llm_provider
    if eff_prov == "auto":
        eff_prov = "openrouter"
    graph = PolyglotCodeAnalyzer().analyze_path(repo_path)
    traces = ingest_traces(traces_path, workflow_id=graph.workflow_id) if traces_path else []
    if not graph.nodes and traces:
        graph = synthesize_graph_from_traces(traces, workflow_id=graph.workflow_id)
    stats = correlate_static_and_runtime(graph, traces)
    plan = OptimizationOrchestrator().build_plan(graph, stats, traces, provider=eff_prov, monthly_run_volume=monthly_run_volume)
    emit_activity(session_id=sid, source="mcp_agent", stage="optimize", status="completed", title="MCP: awo_propose_optimizations", detail=f"{len(plan.candidates)} candidates", metrics={"candidates": len(plan.candidates), "monthly_savings_usd": round(plan.estimated_total_monthly_savings_usd, 4)})
    save_dynamic_session(session_id=sid, workflow_id=graph.workflow_id, source="mcp_agent", provider=eff_prov, graph=graph.model_dump(), stats=stats.model_dump(), plan=plan.model_dump(), traces=compact_traces_for_session(traces))
    return plan.model_dump()


def tool_awo_generate_codemod_diff(
    repo_path: Optional[str] = None,
    codemod_specs: Optional[List[Dict[str, Any]]] = None,
    *,
    source_files: Optional[Dict[str, str]] = None,
) -> Dict[str, Any]:
    sid = f"mcp_{uuid.uuid4().hex[:8]}"
    specs = list(codemod_specs or [])
    with _resolve_repo_or_inline(repo_path, source_files) as root:
        results = apply_codemods_to_repo(root, specs)
    mod_cnt = sum(1 for r in results if r.modified)
    emit_activity(session_id=sid, source="mcp_agent", stage="diffs", status="completed", title="MCP: awo_generate_codemod_diff", detail=f"{mod_cnt} file(s) patched", metrics={"modified_files": mod_cnt})
    return {
        "files": [
            {"file_path": r.file_path, "modified": r.modified, "syntax_valid": r.syntax_valid, "unified_diff": r.unified_diff, "error": r.error}
            for r in results
        ]
    }


def tool_awo_verify_equivalence(workflow_id: str, candidate_ids: List[str], samples: List[Dict[str, Any]]) -> Dict[str, Any]:
    sid = f"mcp_{uuid.uuid4().hex[:8]}"
    pairs = [ShadowSamplePair(**s) for s in samples]
    rep = VerificationGate().evaluate(workflow_id, candidate_ids, pairs)
    emit_activity(session_id=sid, source="mcp_agent", stage="verify", status="completed" if rep.passed else "failed", title=f"MCP: 4-Tier Gate {'PASSED' if rep.passed else 'REJECTED'}", detail=(rep.failures[0] if rep.failures else f"samples={rep.sample_count}"), metrics={"passed": rep.passed, "flips": rep.tier1_decision_flips})
    attach_verification_to_session(workflow_id=workflow_id, verification=rep.model_dump(), source="mcp_agent")
    return rep.model_dump()


def tool_awo_get_savings_report(tenant_id: str = "default", db_path: Optional[str] = None, gain_share_pct: float = 20.0) -> Dict[str, Any]:
    cfg = AWOSettings.from_env()
    target_db = Path(db_path) if db_path else cfg.resolved_db_path()
    ledger = SavingsLedger(target_db)
    try:
        out = {
            "summary": ledger.tenant_summary(tenant_id=tenant_id),
            "invoice": ledger.generate_gain_share_invoice(tenant_id=tenant_id, gain_share_pct=gain_share_pct),
        }
        emit_activity(db_path=target_db, session_id=f"mcp_{tenant_id}", source="mcp_agent", stage="savings", status="completed", title="MCP: awo_get_savings_report", detail=f"saved=${out['summary']['total_saved_usd']:.4f}", metrics={"saved_usd": out["summary"]["total_saved_usd"]})
        return out
    finally:
        ledger.close()


def create_awo_mcp_server(
    name: str = "awo-enterprise-optimizer",
    *,
    enable_legacy_tools: Optional[bool] = None,
    default_db_path: Optional[Path] = None,
) -> MCPServer:
    """Build the AWO Enterprise MCP Server in Instructor-Executor mode (optional legacy uploader gating)."""
    server = MCPServer(name=name, version="2.1.0")
    register_instructor_loop_tools(server, default_db_path=default_db_path)

    @server.tool(name="awo_get_savings_report", description="Retrieve SHA-256 verified savings ledger totals and gain-share invoice.")
    async def awo_get_savings_report(tenant_id: str = "default", db_path: Optional[str] = None, gain_share_pct: float = 20.0) -> str:
        eff_db = db_path or (str(default_db_path) if default_db_path is not None else None)
        return minified_json(await asyncio.to_thread(tool_awo_get_savings_report, tenant_id=tenant_id, db_path=eff_db, gain_share_pct=gain_share_pct))

    include_legacy = enable_legacy_tools if enable_legacy_tools is not None else os.getenv("AWO_ENABLE_LEGACY_MCP_TOOLS", "0").strip() == "1"
    if not include_legacy:
        return server

    @server.tool(name="awo_scan_repo", description="[Legacy Upload Mode] Scan local repo or remote source_files_json into WorkflowGraph IR.")
    async def awo_scan_repo(
        repo_path: Optional[str] = None,
        source_files_json: Union[Dict[str, str], str, None] = None,
        workflow_id: Optional[str] = None,
        summary_only: bool = True,
    ) -> str:
        sf = _coerce_json(source_files_json)
        res = await asyncio.to_thread(tool_awo_scan_repo, repo_path, workflow_id=workflow_id, summary_only=summary_only, source_files=sf)
        return minified_json(res)

    @server.tool(name="awo_analyze_traces", description="[Legacy Upload Mode] Correlate code IR with runtime traces into stats.")
    async def awo_analyze_traces(repo_path: str, traces_path: Optional[str] = None, workflow_id: Optional[str] = None, summary_only: bool = True) -> str:
        return minified_json(await asyncio.to_thread(tool_awo_analyze_traces, repo_path, traces_path=traces_path, workflow_id=workflow_id, summary_only=summary_only))

    @server.tool(name="awo_query_traces", description="[Legacy Upload Mode] Run SQL/Pandas trace telemetry recipes.")
    async def awo_query_traces(
        repo_path: Optional[str] = None,
        traces_path: Optional[str] = None,
        source_files_json: Union[Dict[str, str], str, None] = None,
        recipe: str = "cost_pareto",
        question: Optional[str] = None,
    ) -> str:
        sf = _coerce_json(source_files_json)
        return minified_json(await asyncio.to_thread(tool_awo_query_traces, repo_path=repo_path, traces_path=traces_path, recipe=recipe, question=question, source_files=sf))

    @server.tool(name="awo_optimize_anything", description="[Legacy Upload Mode] Optimize local repo or uploaded source_files_json.")
    async def awo_optimize_anything(
        target_path: Optional[str] = None,
        traces_path: Optional[str] = None,
        source_files_json: Union[Dict[str, str], str, None] = None,
        provider: Optional[str] = None,
        monthly_run_volume: int = 100_000,
        question: Optional[str] = None,
    ) -> str:
        sf = _coerce_json(source_files_json)
        return minified_json(await asyncio.to_thread(tool_awo_optimize_anything, target_path=target_path, traces_path=traces_path, provider=provider, monthly_run_volume=monthly_run_volume, question=question, source_files=sf))

    @server.tool(name="awo_propose_optimizations", description="[Legacy Upload Mode] Propose optimization candidates from repo path.")
    async def awo_propose_optimizations(repo_path: str, traces_path: Optional[str] = None, provider: Optional[str] = None, monthly_run_volume: int = 100_000) -> str:
        return minified_json(await asyncio.to_thread(tool_awo_propose_optimizations, repo_path, traces_path=traces_path, provider=provider, monthly_run_volume=monthly_run_volume))

    @server.tool(name="awo_generate_codemod_diff", description="[Legacy Upload Mode] Generate AST diffs over repo or source_files_json.")
    async def awo_generate_codemod_diff(
        codemod_specs_json: Union[List[Dict[str, Any]], str],
        repo_path: Optional[str] = None,
        source_files_json: Union[Dict[str, str], str, None] = None,
    ) -> str:
        sf = _coerce_json(source_files_json)
        specs = _coerce_json(codemod_specs_json)
        return minified_json(await asyncio.to_thread(tool_awo_generate_codemod_diff, repo_path, specs, source_files=sf))

    @server.tool(name="awo_verify_equivalence", description="[Legacy Upload Mode] Run behavioral equivalence verification.")
    async def awo_verify_equivalence(
        workflow_id: str,
        candidate_ids_json: Union[List[str], str],
        samples_json: Union[List[Dict[str, Any]], str],
    ) -> str:
        return minified_json(await asyncio.to_thread(tool_awo_verify_equivalence, workflow_id, _coerce_json(candidate_ids_json), _coerce_json(samples_json)))

    return server
