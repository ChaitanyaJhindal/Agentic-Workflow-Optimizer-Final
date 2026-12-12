"""Cross-process WAL-backed SQLite Session Store for dynamic Office & Workplace sync."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from awo.config import AWOSettings, scrub_secrets
from awo.engine.activity_log import emit_activity

_SLUG_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _slug(text: str, default: str = "workflow") -> str:
    return (_SLUG_RE.sub("_", str(text or "").strip()).strip("_")[:64] or default).lower()


def _scrub_dump(obj: Any) -> str:
    return scrub_secrets(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str))


def _safe_load(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


def compact_traces_for_session(traces: Sequence[Any], *, max_traces: int = 15) -> List[Dict[str, Any]]:
    """Convert ExecutionTrace models/dicts into compact replay traces for the 2D Pixel Office."""
    out: List[Dict[str, Any]] = []
    for i, tr in enumerate(list(traces)[:max_traces]):
        d = tr.model_dump() if hasattr(tr, "model_dump") else (dict(tr) if isinstance(tr, dict) else {})
        execs = []
        for sp in (d.get("spans") or [])[:25]:
            s = sp if isinstance(sp, dict) else {}
            ov = s.get("output_payload")
            execs.append({
                "agent_id": s.get("node_id") or s.get("name") or f"step_{len(execs) + 1}",
                "model": s.get("model_id"),
                "duration_seconds": round(float(s.get("latency_ms") or 0.0) / 1000.0, 3),
                "tokens": int(s.get("total_tokens") or 0),
                "output": str(ov)[:400] if ov is not None else None,
            })
        out.append({
            "run_id": str(d.get("trace_id") or f"trace_{i + 1}"),
            "duration_seconds": round(float(d.get("total_latency_ms") or 0.0) / 1000.0, 3),
            "total_tokens": int(d.get("total_tokens") or 0),
            "total_cost_usd": round(float(d.get("total_cost_usd") or 0.0), 6),
            "agent_executions": execs,
        })
    return out


class SessionStore:
    """Thread-safe WAL SQLite store persisting dynamic analyzed workflows from all AWO options."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS awo_sessions (
                    session_id TEXT PRIMARY KEY, workflow_id TEXT NOT NULL, workflow_name TEXT NOT NULL,
                    source TEXT NOT NULL, provider TEXT NOT NULL, graph_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL, plan_json TEXT NOT NULL, diffs_json TEXT NOT NULL,
                    diagnostics_json TEXT NOT NULL, traces_json TEXT NOT NULL, verification_json TEXT NOT NULL,
                    pr_markdown TEXT NOT NULL, approved_candidate_ids_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL, created_at REAL NOT NULL, updated_at REAL NOT NULL
                )"""
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_updated ON awo_sessions(updated_at DESC)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_sessions_workflow ON awo_sessions(workflow_id, updated_at DESC)")
            self._conn.commit()

    def _row_to_dict(self, r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "session_id": r["session_id"], "workflow_id": r["workflow_id"], "workflow_name": r["workflow_name"],
            "source": r["source"], "provider": r["provider"], "graph": _safe_load(r["graph_json"], {}),
            "stats": _safe_load(r["stats_json"], {}), "plan": _safe_load(r["plan_json"], {}),
            "diffs": _safe_load(r["diffs_json"], []), "diagnostics": _safe_load(r["diagnostics_json"], {}),
            "traces": _safe_load(r["traces_json"], []), "verification": _safe_load(r["verification_json"], {}),
            "pr_markdown": r["pr_markdown"] or "",
            "approved_candidate_ids": _safe_load(r["approved_candidate_ids_json"], []),
            "metadata": _safe_load(r["metadata_json"], {}),
            "created_at": float(r["created_at"]), "updated_at": float(r["updated_at"]),
        }

    def upsert_session(
        self, *, session_id: Optional[str] = None, workflow_id: str, workflow_name: Optional[str] = None,
        source: str = "drop_ui", provider: str = "openrouter", graph: Optional[Dict[str, Any]] = None,
        stats: Optional[Dict[str, Any]] = None, plan: Optional[Dict[str, Any]] = None,
        diffs: Optional[List[Dict[str, Any]]] = None, diagnostics: Optional[Dict[str, Any]] = None,
        traces: Optional[List[Dict[str, Any]]] = None, verification: Optional[Dict[str, Any]] = None,
        pr_markdown: str = "", approved_candidate_ids: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None, max_sessions: int = 50,
    ) -> Dict[str, Any]:
        sid, now = session_id or f"sess_{uuid.uuid4().hex[:10]}", time.time()
        wf_name = scrub_secrets(str(workflow_name or workflow_id or sid))
        with self._lock:
            existing = self._conn.execute("SELECT * FROM awo_sessions WHERE session_id = ?", (sid,)).fetchone()
            created_at = float(existing["created_at"]) if existing else now
            ex = self._row_to_dict(existing) if existing else {}
            vals = (
                sid, scrub_secrets(str(workflow_id or "dynamic_workflow")), wf_name, source, provider,
                _scrub_dump(graph if graph is not None else ex.get("graph", {})),
                _scrub_dump(stats if stats is not None else ex.get("stats", {})),
                _scrub_dump(plan if plan is not None else ex.get("plan", {})),
                _scrub_dump(diffs if diffs is not None else ex.get("diffs", [])),
                _scrub_dump(diagnostics if diagnostics is not None else ex.get("diagnostics", {})),
                _scrub_dump(traces if traces is not None else ex.get("traces", [])),
                _scrub_dump(verification if verification is not None else ex.get("verification", {})),
                scrub_secrets(pr_markdown or ex.get("pr_markdown", "")),
                _scrub_dump(approved_candidate_ids if approved_candidate_ids is not None else ex.get("approved_candidate_ids", [])),
                _scrub_dump({**ex.get("metadata", {}), **(metadata or {})}),
                created_at, now,
            )
            self._conn.execute(
                """INSERT INTO awo_sessions (
                    session_id, workflow_id, workflow_name, source, provider, graph_json, stats_json,
                    plan_json, diffs_json, diagnostics_json, traces_json, verification_json, pr_markdown,
                    approved_candidate_ids_json, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    workflow_id=excluded.workflow_id, workflow_name=excluded.workflow_name, source=excluded.source,
                    provider=excluded.provider, graph_json=excluded.graph_json, stats_json=excluded.stats_json,
                    plan_json=excluded.plan_json, diffs_json=excluded.diffs_json, diagnostics_json=excluded.diagnostics_json,
                    traces_json=excluded.traces_json, verification_json=excluded.verification_json,
                    pr_markdown=excluded.pr_markdown, approved_candidate_ids_json=excluded.approved_candidate_ids_json,
                    metadata_json=excluded.metadata_json, updated_at=excluded.updated_at""",
                vals,
            )
            self._conn.execute("DELETE FROM awo_sessions WHERE session_id NOT IN (SELECT session_id FROM awo_sessions ORDER BY updated_at DESC LIMIT ?)", (max(5, int(max_sessions)),))
            self._conn.commit()
            row = self._conn.execute("SELECT * FROM awo_sessions WHERE session_id = ?", (sid,)).fetchone()
        return self._row_to_dict(row)  # type: ignore[arg-type]

    def list_sessions(self, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM awo_sessions ORDER BY updated_at DESC LIMIT ?", (max(1, min(int(limit), 100)),)).fetchall()
        return [self._row_to_dict(r) for r in rows]

    def get_session(self, session_id_or_workflow_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM awo_sessions WHERE session_id = ?", (session_id_or_workflow_id,)).fetchone()
            if row is None:
                row = self._conn.execute("SELECT * FROM awo_sessions WHERE workflow_id = ? ORDER BY updated_at DESC LIMIT 1", (session_id_or_workflow_id,)).fetchone()
        return self._row_to_dict(row) if row is not None else None

    def get_latest(self) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM awo_sessions ORDER BY updated_at DESC LIMIT 1").fetchone()
        return self._row_to_dict(row) if row is not None else None

    def update_approved_candidates(self, session_id: str, candidate_ids: List[str]) -> Optional[Dict[str, Any]]:
        cur = self.get_session(session_id)
        if cur is None:
            return None
        return self.upsert_session(session_id=cur["session_id"], workflow_id=cur["workflow_id"], workflow_name=cur["workflow_name"], source=cur["source"], provider=cur["provider"], approved_candidate_ids=list(candidate_ids))

    def attach_verification(self, workflow_id: str, verification: Dict[str, Any], *, session_id: Optional[str] = None) -> Dict[str, Any]:
        target = self.get_session(session_id) if session_id else self.get_session(workflow_id)
        if target is None:
            return self.upsert_session(session_id=session_id or f"verify_{_slug(workflow_id)}_{uuid.uuid4().hex[:6]}", workflow_id=workflow_id, workflow_name=workflow_id, source="mcp_agent", verification=verification)
        return self.upsert_session(session_id=target["session_id"], workflow_id=target["workflow_id"], workflow_name=target["workflow_name"], source=target["source"], provider=target["provider"], verification=verification)

    def record_proxy_call(
        self, *, workflow_id: str, requested_model: str, routed_model: str, cache_status: str,
        latency_ms: float, prompt_tokens: int, completion_tokens: int, baseline_cost_usd: float,
        optimized_cost_usd: float, saved_usd: float, provider: str = "openrouter",
        agent_id: Optional[str] = None, route_reason: str = "", prompt_preview: str = "", response_preview: str = "",
    ) -> Dict[str, Any]:
        wf = workflow_id or "proxy_live"
        sid = f"proxy_{_slug(wf, 'live')}"
        aid = _slug(agent_id or f"proxy_{requested_model.split('/')[-1]}", "proxy_agent")
        cur = self.get_session(sid) or {}
        graph = dict(cur.get("graph") or {"workflow_id": wf, "name": wf, "languages": ["proxy"], "frameworks_detected": ["openai-sdk-proxy"], "nodes": [], "edges": [], "entry_nodes": [], "source_files": []})
        nodes = {n["node_id"]: n for n in (graph.get("nodes") or []) if isinstance(n, dict) and n.get("node_id")}
        node = nodes.get(aid) or {"node_id": aid, "label": agent_id or f"Proxy ({requested_model})", "framework": "awo-proxy", "kind": "llm_call", "dependencies": [], "input_fields": ["messages"], "output_fields": ["completion"], "source_file": "live_proxy"}
        node["model"] = {"provider": provider, "model_id": requested_model}
        if prompt_preview:
            node["prompt"] = {"system_prompt": scrub_secrets(prompt_preview[:300]), "estimated_prompt_tokens": int(prompt_tokens)}
        nodes[aid] = node
        graph["nodes"] = list(nodes.values())

        stats = dict(cur.get("stats") or {"workflow_id": wf, "trace_count": 0, "successful_traces": 0, "mean_latency_ms": 0.0, "mean_tokens": 0.0, "mean_cost_usd": 0.0, "node_stats": {}})
        ns_map = dict(stats.get("node_stats") or {})
        ns = dict(ns_map.get(aid) or {"node_id": aid, "call_count": 0, "mean_latency_ms": 0.0, "mean_prompt_tokens": 0.0, "mean_completion_tokens": 0.0, "mean_total_tokens": 0.0, "mean_cost_usd": 0.0})
        n_prev, tot_tok = int(ns["call_count"]), int(prompt_tokens) + int(completion_tokens)
        n_new = n_prev + 1
        ns.update({
            "call_count": n_new,
            "mean_latency_ms": round((ns["mean_latency_ms"] * n_prev + latency_ms) / n_new, 2),
            "mean_prompt_tokens": round((ns["mean_prompt_tokens"] * n_prev + prompt_tokens) / n_new, 1),
            "mean_completion_tokens": round((ns["mean_completion_tokens"] * n_prev + completion_tokens) / n_new, 1),
            "mean_total_tokens": round((ns["mean_total_tokens"] * n_prev + tot_tok) / n_new, 1),
            "mean_cost_usd": round((ns["mean_cost_usd"] * n_prev + optimized_cost_usd) / n_new, 6),
        })
        ns_map[aid] = ns
        tot_calls = max(1, sum(int(v.get("call_count") or 0) for v in ns_map.values()))
        wf_lat = round(sum(float(v.get("mean_latency_ms") or 0.0) * int(v.get("call_count") or 0) for v in ns_map.values()) / tot_calls, 2)
        wf_tok = round(sum(float(v.get("mean_total_tokens") or 0.0) * int(v.get("call_count") or 0) for v in ns_map.values()) / tot_calls, 1)
        wf_cost = round(sum(float(v.get("mean_cost_usd") or 0.0) * int(v.get("call_count") or 0) for v in ns_map.values()) / tot_calls, 6)
        new_tc = int(stats.get("trace_count") or 0) + 1
        stats.update({"node_stats": ns_map, "trace_count": new_tc, "successful_traces": new_tc, "mean_latency_ms": wf_lat, "mean_tokens": wf_tok, "mean_cost_usd": wf_cost})

        traces = (list(cur.get("traces") or []) + [{"run_id": f"proxy_{stats['trace_count']}", "duration_seconds": round(latency_ms / 1000.0, 3), "total_tokens": tot_tok, "total_cost_usd": round(optimized_cost_usd, 6), "agent_executions": [{"agent_id": aid, "model": routed_model, "duration_seconds": round(latency_ms / 1000.0, 3), "tokens": tot_tok, "output": scrub_secrets(response_preview[:300])}]}])[-15:]
        plan = dict(cur.get("plan") or {"plan_id": f"plan_{sid}", "workflow_id": wf, "provider_mode": provider, "candidates": [], "pareto_candidate_ids": [], "estimated_total_monthly_savings_usd": 0.0})
        cands = {c["candidate_id"]: c for c in (plan.get("candidates") or []) if isinstance(c, dict) and c.get("candidate_id")}
        if routed_model != requested_model:
            cands[f"route_{aid}"] = {"candidate_id": f"route_{aid}", "dimension": "model_routing", "title": f"Proxy complexity route '{aid}' ({requested_model} -> {routed_model})", "description": route_reason or "Live complexity tier downgrade", "target_nodes": [aid], "estimated_latency_reduction_pct": 25.0, "estimated_token_reduction_pct": 0.0, "estimated_cost_reduction_pct": round((saved_usd / baseline_cost_usd) * 100.0, 1) if baseline_cost_usd > 0 else 50.0, "estimated_savings_usd_per_1k_runs": round(max(0.0, saved_usd) * 1000.0, 4), "risk_level": "low", "codemod_specs": [{"from_model": requested_model, "to_model": routed_model}], "evidence": {"from_model": requested_model, "to_model": routed_model}}
        if cache_status.upper().startswith("HIT") or stats["trace_count"] >= 2:
            hit_pct = 100.0 if cache_status.upper().startswith("HIT") else 50.0
            cands[f"cache_{aid}"] = {"candidate_id": f"cache_{aid}", "dimension": "caching", "title": f"Two-Tier Exact+Semantic Cache active on '{aid}' ({cache_status})", "description": f"Live proxy intercept ({cache_status}) eliminating repeat upstream inference", "target_nodes": [aid], "estimated_latency_reduction_pct": 90.0 if cache_status.upper().startswith("HIT") else 45.0, "estimated_token_reduction_pct": hit_pct, "estimated_cost_reduction_pct": hit_pct, "estimated_savings_usd_per_1k_runs": round(max(saved_usd, baseline_cost_usd) * 1000.0, 4), "risk_level": "low", "evidence": {"cache_status": cache_status, "simulated_hit_rate": round(hit_pct / 100.0, 2)}}
        plan["candidates"] = list(cands.values())
        plan["pareto_candidate_ids"] = list(cands.keys())
        plan["estimated_total_monthly_savings_usd"] = round(sum(float(c.get("estimated_savings_usd_per_1k_runs") or 0.0) for c in cands.values()) * 100.0, 2)
        return self.upsert_session(session_id=sid, workflow_id=wf, workflow_name=wf, source="proxy_api", provider=provider, graph=graph, stats=stats, plan=plan, traces=traces)

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur = self._conn.execute("DELETE FROM awo_sessions WHERE session_id = ? OR workflow_id = ?", (session_id, session_id))
            self._conn.commit()
            return int(cur.rowcount or 0) > 0

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def save_dynamic_session(
    *, db_path: Optional[Path] = None, session_id: Optional[str] = None, workflow_id: str,
    workflow_name: Optional[str] = None, source: str = "drop_ui", provider: str = "openrouter",
    graph: Optional[Dict[str, Any]] = None, stats: Optional[Dict[str, Any]] = None,
    plan: Optional[Dict[str, Any]] = None, diffs: Optional[List[Dict[str, Any]]] = None,
    diagnostics: Optional[Dict[str, Any]] = None, traces: Optional[List[Dict[str, Any]]] = None,
    verification: Optional[Dict[str, Any]] = None, pr_markdown: str = "",
    metadata: Optional[Dict[str, Any]] = None, emit_event: bool = True,
) -> Optional[Dict[str, Any]]:
    """Best-effort helper to persist a dynamic codebase session and broadcast WebSocket sync."""
    try:
        target_db = Path(db_path) if db_path is not None else AWOSettings.from_env().resolved_db_path()
        store = SessionStore(target_db)
        try:
            saved = store.upsert_session(session_id=session_id, workflow_id=workflow_id, workflow_name=workflow_name or workflow_id, source=source, provider=provider, graph=graph, stats=stats, plan=plan, diffs=diffs, diagnostics=diagnostics, traces=traces, verification=verification, pr_markdown=pr_markdown, metadata=metadata)
        finally:
            store.close()
        if emit_event:
            nc, cc = len((saved.get("graph") or {}).get("nodes") or []), len((saved.get("plan") or {}).get("candidates") or [])
            emit_activity(db_path=target_db, session_id=saved["session_id"], source=source, stage="session_updated", status="completed", title=f"Office synced: {saved['workflow_name']}", detail=f"{nc} agent(s) • {cc} optimization(s)", metrics={"session_id": saved["session_id"], "workflow_id": saved["workflow_id"], "source": source, "nodes": nc, "candidates": cc})
        return saved
    except Exception:
        return None


def record_proxy_session_call(*, db_path: Optional[Path] = None, **kwargs: Any) -> Optional[Dict[str, Any]]:
    """Best-effort helper to update live proxy session graph/metrics and trigger Office sprite updates."""
    try:
        target_db = Path(db_path) if db_path is not None else AWOSettings.from_env().resolved_db_path()
        store = SessionStore(target_db)
        try:
            saved = store.record_proxy_call(**kwargs)
        finally:
            store.close()
        nodes = (saved.get("graph") or {}).get("nodes") or []
        aid = kwargs.get("agent_id") or (nodes[-1]["node_id"] if nodes else None)
        emit_activity(db_path=target_db, session_id=saved["session_id"], source="proxy_api", stage="session_updated", status="completed", title=f"Proxy call synced: {saved['workflow_name']}", detail=f"{kwargs.get('cache_status', 'MISS')} -> {kwargs.get('routed_model', '')}", metrics={"session_id": saved["session_id"], "workflow_id": saved["workflow_id"], "source": "proxy_api", "agent_id": aid, "routed_model": kwargs.get("routed_model"), "cache_status": kwargs.get("cache_status"), "saved_usd": round(float(kwargs.get("saved_usd") or 0.0), 6), "latency_ms": round(float(kwargs.get("latency_ms") or 0.0), 2)})
        return saved
    except Exception:
        return None


def attach_verification_to_session(*, db_path: Optional[Path] = None, workflow_id: str, verification: Dict[str, Any], session_id: Optional[str] = None, source: str = "mcp_agent") -> Optional[Dict[str, Any]]:
    """Best-effort helper to persist 4-Tier verification results onto the latest workflow session."""
    try:
        target_db = Path(db_path) if db_path is not None else AWOSettings.from_env().resolved_db_path()
        store = SessionStore(target_db)
        try:
            saved = store.attach_verification(workflow_id, verification, session_id=session_id)
        finally:
            store.close()
        emit_activity(db_path=target_db, session_id=saved["session_id"], source=source, stage="session_updated", status="completed" if verification.get("passed") else "failed", title=f"Verification attached: {saved['workflow_name']}", detail=f"passed={verification.get('passed')}", metrics={"session_id": saved["session_id"], "workflow_id": saved["workflow_id"], "source": source, "verification_passed": bool(verification.get("passed"))})
        return saved
    except Exception:
        return None
