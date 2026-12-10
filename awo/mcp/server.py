"""
Framework-Agnostic AWO MCP Server (`mcp.server.mcpserver.MCPServer`):
Progressive disclosure + zero-raw-trace Data Analyst (`awo_query_traces`) + universal
drop-anything entrypoint (`awo_optimize_anything`) minimizing LLM context tokens.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from mcp.server.mcpserver import MCPServer

from awo.analyst.trace_analyst import TraceAnalyst
from awo.billing.savings_ledger import SavingsLedger
from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.config import AWOSettings
from awo.drop_in import optimize_anything
from awo.engine.activity_log import emit_activity
from awo.evaluation.gate import VerificationGate
from awo.indexing.budget_packer import minified_json
from awo.indexing.trace_index import TraceIndex
from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ingestion.generic_traces import synthesize_graph_from_traces
from awo.ingestion.runtime_collector import ingest_traces
from awo.ir.models import WorkflowGraph
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.sandbox.shadow_runner import ShadowSamplePair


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
    repo_path: str,
    workflow_id: Optional[str] = None,
    *,
    summary_only: bool = True,
    node_ids: Optional[List[str]] = None,
) -> Dict[str, Any]:
    sid = f"mcp_{uuid.uuid4().hex[:8]}"
    emit_activity(session_id=sid, source="mcp_agent", stage="graph", status="started", title="MCP: awo_scan_repo", detail=Path(repo_path).name)
    graph = PolyglotCodeAnalyzer().analyze_path(repo_path, workflow_id=workflow_id)
    emit_activity(session_id=sid, source="mcp_agent", stage="graph", status="completed", title="MCP: awo_scan_repo completed", detail=f"{len(graph.nodes)} nodes", metrics={"nodes": len(graph.nodes)})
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
    return {"graph": _compact_graph_dict(graph, summary_only=summary_only, node_ids=node_ids), "stats": stats.model_dump()}


def tool_awo_query_traces(
    repo_path: Optional[str] = None,
    traces_path: Optional[str] = None,
    *,
    workflow_id: Optional[str] = None,
    recipe: str = "cost_pareto",
    question: Optional[str] = None,
    top_k: int = 12,
) -> Dict[str, Any]:
    """Index code + traces into SQLite and execute zero-raw-trace Data Analyst recipes."""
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
            res = asyncio.run(analyst.ask(question, provider=None))
            emit_activity(session_id=sid, source="mcp_agent", stage="analyst", status="completed", title="MCP: awo_query_traces Q&A completed", detail=question[:80], metrics=counts)
            return {"workflow_id": graph.workflow_id, "index_counts": counts, "schema_profile": idx.schema_and_profile(graph.workflow_id), **res}
        res = analyst.run_recipe(recipe, top_k=top_k)
        emit_activity(session_id=sid, source="mcp_agent", stage="analyst", status="completed", title=f"MCP: awo_query_traces ({recipe}) completed", detail=f"{len(res.get('rows', []))} rows", metrics=counts)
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
) -> Dict[str, Any]:
    """Drop-anything optimizer accepting repo, single file, prompt config, or raw traces."""
    return optimize_anything(
        target_path,
        traces=traces_path,
        workflow_id=workflow_id,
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
    plan = OptimizationOrchestrator().build_plan(
        graph, stats, traces, provider=eff_prov, monthly_run_volume=monthly_run_volume,
    )
    emit_activity(session_id=sid, source="mcp_agent", stage="optimize", status="completed", title="MCP: awo_propose_optimizations", detail=f"{len(plan.candidates)} candidates", metrics={"candidates": len(plan.candidates), "monthly_savings_usd": round(plan.estimated_total_monthly_savings_usd, 4)})
    return plan.model_dump()


def tool_awo_generate_codemod_diff(repo_path: str, codemod_specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    sid = f"mcp_{uuid.uuid4().hex[:8]}"
    results = apply_codemods_to_repo(repo_path, codemod_specs)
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


def create_awo_mcp_server(name: str = "awo-enterprise-optimizer") -> MCPServer:
    """Build the AWO Enterprise MCP Server with token-minimal progressive disclosure."""
    server = MCPServer(name=name, version="2.1.0")

    @server.tool(name="awo_scan_repo", description="Scan any code/prompt repo into compact WorkflowGraph IR.")
    def awo_scan_repo(repo_path: str, workflow_id: Optional[str] = None, summary_only: bool = True) -> str:
        return minified_json(tool_awo_scan_repo(repo_path, workflow_id=workflow_id, summary_only=summary_only))

    @server.tool(name="awo_analyze_traces", description="Correlate code IR with OTel/Proxy/CSV/JSONL traces into compact stats.")
    def awo_analyze_traces(repo_path: str, traces_path: Optional[str] = None, workflow_id: Optional[str] = None, summary_only: bool = True) -> str:
        return minified_json(tool_awo_analyze_traces(repo_path, traces_path=traces_path, workflow_id=workflow_id, summary_only=summary_only))

    @server.tool(name="awo_query_traces", description="Run Data-Analyst SQL/Pandas telemetry recipes without dumping raw traces.")
    def awo_query_traces(repo_path: Optional[str] = None, traces_path: Optional[str] = None, recipe: str = "cost_pareto", question: Optional[str] = None) -> str:
        return minified_json(tool_awo_query_traces(repo_path=repo_path, traces_path=traces_path, recipe=recipe, question=question))

    @server.tool(name="awo_optimize_anything", description="Drop any code, prompt config, or traces directory to compute indexed optimization plan & diffs.")
    def awo_optimize_anything(target_path: Optional[str] = None, traces_path: Optional[str] = None, provider: Optional[str] = None, monthly_run_volume: int = 100_000, question: Optional[str] = None) -> str:
        return minified_json(tool_awo_optimize_anything(target_path=target_path, traces_path=traces_path, provider=provider, monthly_run_volume=monthly_run_volume, question=question))

    @server.tool(name="awo_propose_optimizations", description="Run all 6 optimization engines and emit a Pareto-optimal ROI plan.")
    def awo_propose_optimizations(repo_path: str, traces_path: Optional[str] = None, provider: Optional[str] = None, monthly_run_volume: int = 100_000) -> str:
        return minified_json(tool_awo_propose_optimizations(repo_path, traces_path=traces_path, provider=provider, monthly_run_volume=monthly_run_volume))

    @server.tool(name="awo_generate_codemod_diff", description="Generate lossless LibCST/TS unified diffs.")
    def awo_generate_codemod_diff(repo_path: str, codemod_specs_json: str) -> str:
        return minified_json(tool_awo_generate_codemod_diff(repo_path, json.loads(codemod_specs_json)))

    @server.tool(name="awo_verify_equivalence", description="Run 4-Tier statistical behavioral equivalence verification with paired bootstrap 95% CIs.")
    def awo_verify_equivalence(workflow_id: str, candidate_ids_json: str, samples_json: str) -> str:
        return minified_json(tool_awo_verify_equivalence(workflow_id, json.loads(candidate_ids_json), json.loads(samples_json)))

    @server.tool(name="awo_get_savings_report", description="Retrieve SHA-256 verified savings ledger totals and gain-share invoice.")
    def awo_get_savings_report(tenant_id: str = "default", db_path: Optional[str] = None, gain_share_pct: float = 20.0) -> str:
        return minified_json(tool_awo_get_savings_report(tenant_id=tenant_id, db_path=db_path, gain_share_pct=gain_share_pct))

    return server
