"""
Universal "Drop Anything" Optimizer (`AWOOptimizer` & `optimize_anything`):
Accepts arbitrary repos, ZIP archives, notebooks, polyglot scripts (Py/TS/Go/Java/RS/etc.),
YAML/TOML/Markdown/Jinja prompts, uploaded `{file_path: content}` maps, or OTel/CSV/JSONL/JSON
traces — emitting live ActivityLog steps for the UI plus diffs, indexed diagnostics & ROI plans.
"""

from __future__ import annotations

import tempfile
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from awo.analyst.trace_analyst import TraceAnalyst
from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.config import AWOSettings, run_coro_safely
from awo.engine.activity_log import emit_activity
from awo.engine.session_store import compact_traces_for_session, save_dynamic_session
from awo.indexing.search_index import HybridSearchIndex
from awo.indexing.trace_index import TraceIndex
from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ingestion.generic_traces import synthesize_graph_from_traces
from awo.ingestion.runtime_collector import ingest_traces
from awo.ingestion.shared import SKIP_DIRS
from awo.integrations.github_app.pr_linter import PRLinter
from awo.ir.context_models import DeepContextAuditReport
from awo.ir.models import ExecutionTrace, WorkflowGraph
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.providers.base import BaseLLMProvider
from awo.reports.context_audit import render_context_audit_markdown

DropInputs = Union[str, Path, Sequence[Union[str, Path]], Dict[str, str], None]

_CODE_AND_PROMPT_EXTS = frozenset({
    ".py", ".ipynb", ".ts", ".tsx", ".js", ".mjs", ".jsx", ".cjs",
    ".yaml", ".yml", ".toml", ".md", ".txt", ".prompt", ".jinja", ".j2", ".json",
    ".go", ".java", ".rb", ".rs", ".cs", ".php", ".swift", ".kt",
})
_TRACE_ONLY_EXTS = frozenset({".csv", ".jsonl", ".ndjson", ".sqlite", ".sqlite3", ".db"})
_TRACE_JSON_KEYS = ('"resourceSpans"', '"agent_executions"', '"trace_id"', '"run_id"', '"spans"')


def _is_safe_rel_path(rel_str: str) -> Path:
    rel = Path(rel_str)
    if rel.is_absolute() or ".." in rel.parts or ":" in rel_str:
        raise ValueError(f"Unsafe relative path in dropped bundle: '{rel_str}'")
    return rel


def _looks_like_trace_json(path: Path) -> bool:
    if path.suffix.lower() != ".json":
        return False
    if any(t in path.name.lower() for t in ("trace", "span", "log", "otel")):
        return True
    try:
        head = path.read_text(encoding="utf-8", errors="replace")[:4096]
    except Exception:
        return False
    return any(tok in head for tok in _TRACE_JSON_KEYS)


def _extract_zip_safely(
    zip_path: Path,
    dest_dir: Path,
    *,
    max_files: int = 500,
    max_bytes: int = 25 * 1024 * 1024,
) -> int:
    dest_root = dest_dir.resolve()
    extracted = 0
    total_bytes = 0
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            raw_name = info.filename.replace("\\", "/")
            posix = PurePosixPath(raw_name)
            if raw_name.startswith("/") or ":" in raw_name or ".." in posix.parts:
                raise ValueError(f"Unsafe zip member path: '{info.filename}'")
            if any(part in SKIP_DIRS for part in posix.parts):
                continue
            extracted += 1
            total_bytes += max(0, int(info.file_size))
            if extracted > max_files or total_bytes > max_bytes:
                raise ValueError("ZIP archive exceeds safe ingestion limits (max 500 files / 25 MB).")
            data = zf.read(info.filename)
            if b"\x00" in data:
                continue
            target = (dest_root / Path(*posix.parts)).resolve()
            target.relative_to(dest_root)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    return extracted


def _classify_dropped_paths(paths: Sequence[Path]) -> Tuple[List[Path], List[Path]]:
    code_paths: List[Path] = []
    trace_paths: List[Path] = []
    for p in paths:
        if not p.exists():
            continue
        if p.is_file():
            suf = p.suffix.lower()
            if suf in _TRACE_ONLY_EXTS or _looks_like_trace_json(p):
                trace_paths.append(p)
            else:
                code_paths.append(p)
        elif p.is_dir():
            code_paths.append(p)
            for sub in sorted(p.rglob("*")):
                if any(part in SKIP_DIRS for part in sub.parts) or not sub.is_file():
                    continue
                if sub.suffix.lower() in _TRACE_ONLY_EXTS or _looks_like_trace_json(sub):
                    trace_paths.append(sub)
    return code_paths, trace_paths


def _record_step(
    steps: List[Dict[str, Any]],
    *,
    sid: str,
    source: str,
    act_db: Path,
    stage: str,
    label: str,
    detail: str,
    started: float,
    metrics: Optional[Dict[str, Any]] = None,
) -> None:
    dur = round((time.perf_counter() - started) * 1000.0, 2)
    m = dict(metrics or {})
    steps.append({"step": stage, "label": label, "status": "completed", "duration_ms": dur, "detail": detail, "metrics": m})
    emit_activity(db_path=act_db, session_id=sid, source=source, stage=stage, status="completed", title=label, detail=detail, metrics={"duration_ms": dur, **m})


class AWOOptimizer:
    """Zero-assumption, schema-agnostic workflow optimization engine."""

    def __init__(self, settings: Optional[AWOSettings] = None) -> None:
        self.settings = settings or AWOSettings.from_env()

    async def optimize_async(
        self,
        inputs: DropInputs = None,
        *,
        traces: Union[str, Path, Sequence[Any], Dict[str, Any], None] = None,
        workflow_id: Optional[str] = None,
        provider: Optional[str] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        monthly_run_volume: int = 100_000,
        question: Optional[str] = None,
        include_diffs: bool = True,
        index_db_path: Union[str, Path] = ":memory:",
        source: str = "drop_ui",
        session_id: Optional[str] = None,
        activity_db_path: Optional[Path] = None,
        enable_llm_reasoning: bool = False,
    ) -> Dict[str, Any]:
        from awo.mcp.loop_verifier import create_loop_provider, resolve_optimizer_provider

        eff_provider = provider or resolve_optimizer_provider(self.settings)
        sid = session_id or f"sess_{uuid.uuid4().hex[:10]}"
        act_db = Path(activity_db_path) if activity_db_path is not None else self.settings.resolved_db_path()
        steps: List[Dict[str, Any]] = []
        emit_activity(db_path=act_db, session_id=sid, source=source, stage="ingest", status="started", title="Drop-Anything Session Started", detail=f"workflow={workflow_id or 'auto'} provider={eff_provider}")

        with tempfile.TemporaryDirectory(prefix="awo_drop_") as td:
            root_tmp = Path(td)
            t0 = time.perf_counter()
            raw_paths: List[Path] = []
            if isinstance(inputs, dict):
                for rel_s, content in inputs.items():
                    dest = (root_tmp / _is_safe_rel_path(rel_s)).resolve()
                    dest.relative_to(root_tmp.resolve())
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    dest.write_text(str(content), encoding="utf-8")
                raw_paths.append(root_tmp)
            elif isinstance(inputs, (str, Path)):
                raw_paths.append(Path(inputs))
            elif inputs is not None:
                raw_paths.extend(Path(x) for x in inputs)

            expanded_paths: List[Path] = []
            for p in raw_paths:
                if p.is_file() and p.suffix.lower() == ".zip":
                    z_dir = root_tmp / f"zip_{p.stem}"
                    _extract_zip_safely(p, z_dir)
                    expanded_paths.append(z_dir)
                else:
                    expanded_paths.append(p)

            code_targets, trace_targets = _classify_dropped_paths(expanded_paths)
            if traces is not None:
                trace_targets.append(traces)

            all_traces: List[ExecutionTrace] = []
            seen_tids: set[str] = set()
            for tr_src in trace_targets:
                for tr in ingest_traces(tr_src, workflow_id=workflow_id):
                    if tr.trace_id not in seen_tids:
                        seen_tids.add(tr.trace_id)
                        all_traces.append(tr)
            _record_step(steps, sid=sid, source=source, act_db=act_db, stage="ingest", label="Ingest & Classify Inputs", detail=f"{len(code_targets)} code target(s), {len(all_traces)} trace(s)", started=t0, metrics={"code_targets": len(code_targets), "traces": len(all_traces)})

            t1 = time.perf_counter()
            graphs = [PolyglotCodeAnalyzer().analyze_path(cp, workflow_id=workflow_id) for cp in code_targets if cp.is_dir() or cp.suffix.lower() in _CODE_AND_PROMPT_EXTS]
            merged_nodes, merged_edges, src_files = [], [], []
            seen_nids, langs, fws = set(), set(), set()
            for g in graphs:
                langs.update(g.languages)
                fws.update(g.frameworks_detected)
                src_files.extend(g.source_files)
                merged_edges.extend(g.edges)
                for n in g.nodes:
                    if n.node_id not in seen_nids:
                        seen_nids.add(n.node_id)
                        merged_nodes.append(n)

            wf_id = workflow_id or (graphs[0].workflow_id if graphs else (all_traces[0].workflow_id if all_traces else "dropped_workflow"))
            graph = WorkflowGraph(workflow_id=wf_id, name=wf_id, root_dir=graphs[0].root_dir if graphs else "", languages=sorted(langs), frameworks_detected=sorted(fws), nodes=merged_nodes, edges=merged_edges, entry_nodes=sorted({n.node_id for n in merged_nodes if n.node_id not in {e.target_node for e in merged_edges}}), source_files=src_files)
            if not graph.nodes and all_traces:
                graph = synthesize_graph_from_traces(all_traces, workflow_id=wf_id)
            stats = correlate_static_and_runtime(graph, all_traces)
            _record_step(steps, sid=sid, source=source, act_db=act_db, stage="graph", label="Build Workflow Graph IR", detail=f"{len(graph.nodes)} nodes, langs={','.join(graph.languages) or 'trace-only'}", started=t1, metrics={"nodes": len(graph.nodes), "edges": len(graph.edges)})

            idx = TraceIndex(index_db_path)
            try:
                t2 = time.perf_counter()
                index_counts = idx.index_workflow(graph, all_traces)
                HybridSearchIndex().build(graph, all_traces)
                _record_step(steps, sid=sid, source=source, act_db=act_db, stage="index", label="SQLite & Hybrid Indexing", detail=f"{index_counts.get('spans', 0)} spans & {index_counts.get('nodes', 0)} nodes indexed", started=t2, metrics=index_counts)

                t3 = time.perf_counter()
                analyst = TraceAnalyst(idx, wf_id)
                diagnostics = {
                    "cost_pareto": analyst.run_recipe("cost_pareto", top_k=8)["rows"],
                    "latency_bottlenecks": analyst.run_recipe("latency_bottlenecks", top_k=8)["rows"],
                    "handoff_bloat": analyst.run_recipe("handoff_bloat", top_k=8)["rows"],
                    "error_clusters": analyst.run_recipe("error_clusters", top_k=8)["rows"],
                }
                question_answer = await analyst.ask(question, provider=llm_provider) if question else None
                _record_step(steps, sid=sid, source=source, act_db=act_db, stage="analyst", label="Run Trace Data Analyst", detail="4 zero-token recipes computed" + (" + Q&A" if question_answer else ""), started=t3, metrics={"pareto_rows": len(diagnostics["cost_pareto"]), "error_clusters": len(diagnostics["error_clusters"])})
            finally:
                idx.close()

            t4 = time.perf_counter()
            auto_prov = create_loop_provider(eff_provider, self.settings) if (enable_llm_reasoning and llm_provider is None) else None
            eff_llm = llm_provider or auto_prov
            try:
                plan = await OptimizationOrchestrator().build_plan_async(
                    graph,
                    stats,
                    all_traces,
                    provider=eff_provider,
                    monthly_run_volume=monthly_run_volume,
                    llm_provider=eff_llm,
                    use_llm_reasoning=eff_llm is not None,
                    routing_db_path=act_db,
                )
            finally:
                if auto_prov is not None:
                    try:
                        await auto_prov.aclose()
                    except Exception:
                        pass
            ctx_md = render_context_audit_markdown(DeepContextAuditReport(**plan.context_audit)) if plan.context_audit else ""
            _record_step(steps, sid=sid, source=source, act_db=act_db, stage="optimize", label="7-Engine Pareto Optimizer", detail=f"{len(plan.candidates)} candidates (~${plan.estimated_total_monthly_savings_usd:.2f}/mo savings)", started=t4, metrics={"candidates": len(plan.candidates), "monthly_savings_usd": round(plan.estimated_total_monthly_savings_usd, 4)})

            t5 = time.perf_counter()
            diffs: List[Dict[str, Any]] = []
            pr_markdown = ""
            if include_diffs and code_targets:
                specs = [sp for c in plan.candidates for sp in c.codemod_specs]
                for cp in code_targets:
                    if cp.is_dir() or cp.is_file():
                        for cm in apply_codemods_to_repo(cp, specs):
                            if cm.modified:
                                diffs.append({"file_path": cm.file_path, "modified": True, "unified_diff": cm.unified_diff})
                if code_targets[0].is_dir():
                    try:
                        pr_markdown = PRLinter().lint_repo(code_targets[0], workflow_id=wf_id, traces=all_traces, provider=eff_provider, monthly_run_volume=monthly_run_volume).markdown_comment
                    except Exception:
                        pr_markdown = ""
            _record_step(steps, sid=sid, source=source, act_db=act_db, stage="diffs", label="Lossless Codemod Diffs & PR Review", detail=f"{len(diffs)} patch(es) generated", started=t5, metrics={"diffs": len(diffs)})

            detected_files = sorted(set(src_files))[:80]
            graph_d, stats_d, plan_d = graph.model_dump(), stats.model_dump(), plan.model_dump()
            save_dynamic_session(
                db_path=act_db, session_id=sid, workflow_id=wf_id, source=source, provider=eff_provider,
                graph=graph_d, stats=stats_d, plan=plan_d, diffs=diffs, diagnostics=diagnostics,
                traces=compact_traces_for_session(all_traces), pr_markdown=pr_markdown,
                metadata={
                    "detected_files": detected_files,
                    "index_counts": index_counts,
                    "question_answer": question_answer,
                    "context_audit": plan.context_audit,
                    "context_audit_markdown": ctx_md,
                    "parallel_diagnostics": plan.parallel_diagnostics,
                    "routing_audit": plan.routing_audit,
                },
            )
            return {
                "session_id": sid,
                "workflow_id": wf_id,
                "provider": eff_provider,
                "pipeline_steps": steps,
                "detected_files": detected_files,
                "pr_markdown": pr_markdown,
                "graph": graph_d,
                "stats": stats_d,
                "index_counts": index_counts,
                "diagnostics": diagnostics,
                "question_answer": question_answer,
                "plan": plan_d,
                "diffs": diffs,
                "context_audit": plan.context_audit,
                "context_audit_markdown": ctx_md,
                "parallel_diagnostics": plan.parallel_diagnostics,
                "routing_audit": plan.routing_audit,
            }

    def optimize(self, inputs: DropInputs = None, **kwargs: Any) -> Dict[str, Any]:
        """Synchronous convenience wrapper around `optimize_async`."""
        return run_coro_safely(self.optimize_async(inputs, **kwargs))


def optimize_anything(inputs: DropInputs = None, **kwargs: Any) -> Dict[str, Any]:
    """Convenience entrypoint: drop any codebase, prompt bundle, or traces and optimize."""
    import time
    from awo.tracing import TraceKey, record_trace, trace_scope

    t0 = time.perf_counter()
    with trace_scope(caller="awo.drop_in.optimize_anything"):
        res = AWOOptimizer().optimize(inputs, **kwargs)
    if isinstance(res, dict):
        wf = str(res.get("workflow_name") or res.get("workflow_id") or "")
        record_trace(
            trace_key=TraceKey.PIPELINE_OPTIMIZE, workflow_name=wf, status="ok",
            title=f"Pipeline optimize ({wf or 'drop_in'})", latency_ms=(time.perf_counter() - t0) * 1000.0,
            output_data={"candidates": len(res.get("candidates") or []), "baseline_cost_usd": res.get("baseline_cost_usd")},
        )
    return res
