"""
Command-Line Interface for Agentic Workflow Optimizer (AWO v2.1).
Commands: scan | analyze | optimize | drop | query | proxy | savings | mcp
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import List, Optional

from awo.analyst.trace_analyst import TraceAnalyst
from awo.billing.savings_ledger import SavingsLedger
from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.config import AWOSettings
from awo.drop_in import optimize_anything
from awo.indexing.trace_index import TraceIndex
from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ingestion.generic_traces import synthesize_graph_from_traces
from awo.ingestion.runtime_collector import ingest_traces
from awo.mcp.loop_verifier import resolve_optimizer_provider
from awo.optimizers.orchestrator import OptimizationOrchestrator


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="awo",
        description="Agentic Workflow Optimizer v2.1 — Drop-Anything Enterprise AI Optimization",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_scan = sub.add_parser("scan", help="Scan Python/TS/Prompt codebase into canonical WorkflowGraph IR")
    p_scan.add_argument("path", help="Repository or workflow file path")
    p_scan.add_argument("--workflow-id", default=None)

    p_ana = sub.add_parser("analyze", help="Correlate static code IR with OTel/Proxy/Generic runtime traces")
    p_ana.add_argument("path", help="Repository or workflow path")
    p_ana.add_argument("--traces", default=None, help="Path to OTel JSON, Proxy SQLite/JSONL, CSV, or traces dir")

    p_opt = sub.add_parser("optimize", help="Run 6-engine optimizer & emit ROI plan (+ optional codemod diffs)")
    p_opt.add_argument("path", help="Repository or workflow path")
    p_opt.add_argument("--traces", default=None)
    p_opt.add_argument("--provider", choices=["gemini", "openrouter", "groq"], default=None)
    p_opt.add_argument("--monthly-runs", type=int, default=100_000)
    p_opt.add_argument("--diff", action="store_true", help="Include lossless unified codemod diffs")

    p_drop = sub.add_parser("drop", help="Drop anything (code, prompts, or traces) and optimize + diagnose")
    p_drop.add_argument("path", help="File, folder, or trace bundle path")
    p_drop.add_argument("--traces", default=None)
    p_drop.add_argument("--provider", choices=["gemini", "openrouter", "groq"], default=None)
    p_drop.add_argument("--monthly-runs", type=int, default=100_000)
    p_drop.add_argument("--question", default=None)
    p_drop.add_argument("--diff", action="store_true")

    p_qry = sub.add_parser("query", help="Run indexed SQL/Pandas Data-Analyst recipes or questions on traces")
    p_qry.add_argument("path", help="Trace file/dir or repository path")
    p_qry.add_argument("--traces", default=None)
    p_qry.add_argument("--recipe", default="cost_pareto", choices=list(TraceAnalyst.RECIPES))
    p_qry.add_argument("--question", default=None)

    p_proxy = sub.add_parser("proxy", help="Start OpenAI-compatible AWO Enterprise Optimization Proxy")
    p_proxy.add_argument("--host", default="127.0.0.1")
    p_proxy.add_argument("--port", type=int, default=8100)

    p_sav = sub.add_parser("savings", help="Inspect tamper-evident SHA-256 verified savings & gain-share invoice")
    p_sav.add_argument("--tenant", default="default")
    p_sav.add_argument("--db", default=None)
    p_sav.add_argument("--gain-share-pct", type=float, default=20.0)

    sub.add_parser("mcp", help="Run AWO MCP Server over stdio")
    tr_p = sub.add_parser("traces", help="Inspect admin execution traces")
    tr_sub = tr_p.add_subparsers(dest="traces_cmd")
    tr_sub.add_parser("keys", help="List trace keys")
    tr_ls = tr_sub.add_parser("list", help="List traced sessions")
    tr_ls.add_argument("--harness", default=None)
    tr_ls.add_argument("--limit", type=int, default=20)
    tr_ls.add_argument("--db", default=None)
    tr_sh = tr_sub.add_parser("show", help="Show trace session detail")
    tr_sh.add_argument("session_id")
    tr_sh.add_argument("--db", default=None)

    args = parser.parse_args(argv)
    cfg = AWOSettings.from_env()
    default_prov = resolve_optimizer_provider(cfg)

    if args.command == "scan":
        graph = PolyglotCodeAnalyzer().analyze_path(args.path, workflow_id=args.workflow_id)
        print(json.dumps(graph.model_dump(), indent=2))
        return 0

    if args.command == "analyze":
        graph = PolyglotCodeAnalyzer().analyze_path(args.path)
        traces = ingest_traces(args.traces, workflow_id=graph.workflow_id) if args.traces else []
        if not graph.nodes and traces:
            graph = synthesize_graph_from_traces(traces, workflow_id=graph.workflow_id)
        stats = correlate_static_and_runtime(graph, traces)
        print(json.dumps({"graph": graph.model_dump(), "stats": stats.model_dump()}, indent=2))
        return 0

    if args.command == "optimize":
        prov = args.provider or default_prov
        graph = PolyglotCodeAnalyzer().analyze_path(args.path)
        traces = ingest_traces(args.traces, workflow_id=graph.workflow_id) if args.traces else []
        if not graph.nodes and traces:
            graph = synthesize_graph_from_traces(traces, workflow_id=graph.workflow_id)
        stats = correlate_static_and_runtime(graph, traces)
        plan = OptimizationOrchestrator().build_plan(
            graph, stats, traces, provider=prov, monthly_run_volume=args.monthly_runs,
        )
        out = {"plan": plan.model_dump()}
        if args.diff:
            specs = [sp for c in plan.candidates for sp in c.codemod_specs]
            cms = apply_codemods_to_repo(args.path, specs)
            out["diffs"] = [
                {"file_path": cm.file_path, "modified": cm.modified, "unified_diff": cm.unified_diff}
                for cm in cms
                if cm.modified
            ]
        print(json.dumps(out, indent=2))
        return 0

    if args.command == "drop":
        res = optimize_anything(
            args.path,
            traces=args.traces,
            provider=args.provider or default_prov,
            monthly_run_volume=args.monthly_runs,
            question=args.question,
            include_diffs=bool(args.diff),
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "query":
        p = Path(args.path)
        traces = ingest_traces(args.traces or args.path)
        graph = PolyglotCodeAnalyzer().analyze_path(p) if p.exists() else synthesize_graph_from_traces(traces)
        if not graph.nodes and traces:
            graph = synthesize_graph_from_traces(traces, workflow_id=graph.workflow_id)
        idx = TraceIndex()
        try:
            idx.index_workflow(graph, traces)
            analyst = TraceAnalyst(idx, graph.workflow_id)
            if args.question:
                out = asyncio.run(analyst.ask(args.question, provider=None))
            else:
                out = analyst.run_recipe(args.recipe)
            print(json.dumps(out, indent=2))
            return 0
        finally:
            idx.close()

    if args.command == "proxy":
        import uvicorn
        from awo.gateway.proxy import create_proxy_app

        uvicorn.run(create_proxy_app(), host=args.host, port=args.port)
        return 0

    if args.command == "savings":
        db_path = Path(args.db) if args.db else cfg.resolved_db_path()
        ledger = SavingsLedger(db_path)
        try:
            payload = {
                "summary": ledger.tenant_summary(args.tenant),
                "invoice": ledger.generate_gain_share_invoice(args.tenant, gain_share_pct=args.gain_share_pct),
            }
            print(json.dumps(payload, indent=2))
        finally:
            ledger.close()
        return 0

    if args.command == "mcp":
        from awo.mcp.server import create_awo_mcp_server

        create_awo_mcp_server().run()
        return 0

    if args.command == "traces":
        from awo.tracing import TRACE_KEY_CATALOG, AdminTraceStore

        if getattr(args, "traces_cmd", None) == "keys":
            print(json.dumps(TRACE_KEY_CATALOG, indent=2))
            return 0
        db_p = Path(args.db) if getattr(args, "db", None) else cfg.resolved_db_path()
        store = AdminTraceStore(db_p)
        try:
            if args.traces_cmd == "show":
                print(json.dumps(store.get_session_detail(args.session_id) or {}, indent=2))
            else:
                print(json.dumps(store.list_sessions(limit=getattr(args, "limit", 20), harness=getattr(args, "harness", None)), indent=2))
        finally:
            store.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
