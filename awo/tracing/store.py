"""
Thread-safe WAL SQLite Admin Trace Store for complete MCP, LLM, Compiler, and Gate observability.
Every persisted payload is secret-scrubbed and never exposed to external MCP clients.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from awo.config import scrub_secrets


def _safe_json(obj: Any, max_chars: int = 24_000) -> str:
    raw = json.dumps(obj if obj is not None else {}, ensure_ascii=False, separators=(",", ":"), default=str)
    scrubbed = scrub_secrets(raw)
    if len(scrubbed) <= max_chars:
        return scrubbed
    preview = scrubbed[: max(128, max_chars - 80)]
    return json.dumps({"truncated": True, "original_chars": len(scrubbed), "preview": preview}, ensure_ascii=False)


def _safe_load(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


class AdminTraceStore:
    """Admin-only WAL SQLite trace store tracking sessions, MCP turns, costs, latencies, and re-iterations."""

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
                """CREATE TABLE IF NOT EXISTS awo_admin_trace_sessions (
                    session_id TEXT PRIMARY KEY,
                    workflow_name TEXT NOT NULL,
                    harness TEXT NOT NULL,
                    status TEXT NOT NULL,
                    turn_count INTEGER NOT NULL DEFAULT 0,
                    reiteration_count INTEGER NOT NULL DEFAULT 0,
                    llm_call_count INTEGER NOT NULL DEFAULT 0,
                    total_prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    total_completion_tokens INTEGER NOT NULL DEFAULT 0,
                    total_awo_cost_usd REAL NOT NULL DEFAULT 0.0,
                    total_latency_ms REAL NOT NULL DEFAULT 0.0,
                    estimated_monthly_savings_usd REAL NOT NULL DEFAULT 0.0,
                    measured_cost_delta_pct REAL NOT NULL DEFAULT 0.0,
                    measured_latency_delta_pct REAL NOT NULL DEFAULT 0.0,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    started_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )"""
            )
            self._conn.execute(
                """CREATE TABLE IF NOT EXISTS awo_admin_trace_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT UNIQUE NOT NULL,
                    session_id TEXT NOT NULL,
                    trace_key TEXT NOT NULL,
                    turn_number INTEGER NOT NULL DEFAULT 0,
                    harness TEXT NOT NULL DEFAULT 'unknown',
                    caller TEXT NOT NULL DEFAULT '',
                    status TEXT NOT NULL DEFAULT 'ok',
                    title TEXT NOT NULL DEFAULT '',
                    latency_ms REAL NOT NULL DEFAULT 0.0,
                    cost_usd REAL NOT NULL DEFAULT 0.0,
                    prompt_tokens INTEGER NOT NULL DEFAULT 0,
                    completion_tokens INTEGER NOT NULL DEFAULT 0,
                    model_id TEXT NOT NULL DEFAULT '',
                    provider TEXT NOT NULL DEFAULT '',
                    input_json TEXT NOT NULL DEFAULT '{}',
                    output_json TEXT NOT NULL DEFAULT '{}',
                    metrics_json TEXT NOT NULL DEFAULT '{}',
                    error TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL
                )"""
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_admin_tr_sess ON awo_admin_trace_events(session_id, id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_admin_tr_key ON awo_admin_trace_events(trace_key, id)")
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_admin_tr_har ON awo_admin_trace_events(harness, id)")
            self._conn.commit()

    def record_event(
        self,
        *,
        session_id: str,
        trace_key: str,
        workflow_name: str = "",
        harness: str = "unknown",
        turn_number: int = 0,
        caller: str = "",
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
    ) -> Dict[str, Any]:
        sid = str(session_id or "global").strip() or "global"
        key = str(trace_key or "unknown").strip()
        har = str(harness or "unknown").strip() or "unknown"
        wf = scrub_secrets(str(workflow_name or ""))
        eid = f"tr_{uuid.uuid4().hex[:12]}"
        now = time.time()
        clean_title = scrub_secrets(str(title or key))
        clean_err = scrub_secrets(str(error or ""))[:1000]
        in_j = _safe_json(input_data)
        out_j = _safe_json(output_data)
        m_dict = dict(metrics or {})
        m_j = _safe_json(m_dict)

        turn_inc = 1 if key.startswith("mcp.turn.") and key != "mcp.turn.status" else 0
        reit_inc = 1 if key.startswith("mcp.reiterate.") else 0
        llm_inc = 1 if key.startswith("llm.") else 0
        lat_val = round(max(0.0, float(latency_ms or 0.0)), 3)
        cost_val = round(max(0.0, float(cost_usd or 0.0)), 8)
        pt = max(0, int(prompt_tokens or 0))
        ct = max(0, int(completion_tokens or 0))

        sess_status = (
            "completed" if key == "mcp.session.complete"
            else ("aborted" if key == "mcp.session.abort"
                  else ("reiterating" if key.startswith("mcp.reiterate.") else "active"))
        )
        est_sav = float(m_dict.get("estimated_monthly_savings_usd") or 0.0)
        cost_delta = float(m_dict.get("cost_delta_pct") or 0.0) if key == "improvement.wave_delta" else 0.0
        lat_delta = float(m_dict.get("latency_delta_pct") or 0.0) if key == "improvement.wave_delta" else 0.0

        with self._lock:
            eff_turn = int(turn_number)
            if turn_inc and eff_turn <= 0:
                s_row = self._conn.execute(
                    "SELECT turn_count FROM awo_admin_trace_sessions WHERE session_id = ?", (sid,)
                ).fetchone()
                eff_turn = (int(s_row["turn_count"]) + 1) if s_row is not None else 1
            self._conn.execute(
                """INSERT INTO awo_admin_trace_events (
                    event_id, session_id, trace_key, turn_number, harness, caller, status, title,
                    latency_ms, cost_usd, prompt_tokens, completion_tokens, model_id, provider,
                    input_json, output_json, metrics_json, error, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (eid, sid, key, eff_turn, har, caller, status, clean_title, lat_val, cost_val, pt, ct, model_id, provider, in_j, out_j, m_j, clean_err, now),
            )
            self._conn.execute(
                """INSERT INTO awo_admin_trace_sessions (
                    session_id, workflow_name, harness, status, turn_count, reiteration_count, llm_call_count,
                    total_prompt_tokens, total_completion_tokens, total_awo_cost_usd, total_latency_ms,
                    estimated_monthly_savings_usd, measured_cost_delta_pct, measured_latency_delta_pct,
                    metadata_json, started_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '{}', ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    workflow_name = CASE WHEN excluded.workflow_name != '' THEN excluded.workflow_name ELSE awo_admin_trace_sessions.workflow_name END,
                    harness = CASE WHEN excluded.harness != 'unknown' THEN excluded.harness ELSE awo_admin_trace_sessions.harness END,
                    status = CASE
                        WHEN excluded.status IN ('completed', 'aborted') THEN excluded.status
                        WHEN awo_admin_trace_sessions.status IN ('completed', 'aborted') THEN awo_admin_trace_sessions.status
                        ELSE excluded.status
                    END,
                    turn_count = awo_admin_trace_sessions.turn_count + excluded.turn_count,
                    reiteration_count = awo_admin_trace_sessions.reiteration_count + excluded.reiteration_count,
                    llm_call_count = awo_admin_trace_sessions.llm_call_count + excluded.llm_call_count,
                    total_prompt_tokens = awo_admin_trace_sessions.total_prompt_tokens + excluded.total_prompt_tokens,
                    total_completion_tokens = awo_admin_trace_sessions.total_completion_tokens + excluded.total_completion_tokens,
                    total_awo_cost_usd = ROUND(awo_admin_trace_sessions.total_awo_cost_usd + excluded.total_awo_cost_usd, 8),
                    total_latency_ms = ROUND(awo_admin_trace_sessions.total_latency_ms + excluded.total_latency_ms, 3),
                    estimated_monthly_savings_usd = CASE WHEN excluded.estimated_monthly_savings_usd > 0 THEN excluded.estimated_monthly_savings_usd ELSE awo_admin_trace_sessions.estimated_monthly_savings_usd END,
                    measured_cost_delta_pct = CASE WHEN excluded.measured_cost_delta_pct != 0 THEN excluded.measured_cost_delta_pct ELSE awo_admin_trace_sessions.measured_cost_delta_pct END,
                    measured_latency_delta_pct = CASE WHEN excluded.measured_latency_delta_pct != 0 THEN excluded.measured_latency_delta_pct ELSE awo_admin_trace_sessions.measured_latency_delta_pct END,
                    updated_at = excluded.updated_at""",
                (sid, wf or sid, har, sess_status, turn_inc, reit_inc, llm_inc, pt, ct, cost_val, lat_val, est_sav, cost_delta, lat_delta, now, now),
            )
            self._conn.commit()
        return {"event_id": eid, "session_id": sid, "trace_key": key, "created_at": now}

    @staticmethod
    def _row_to_event(r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "id": int(r["id"]), "event_id": r["event_id"], "session_id": r["session_id"],
            "trace_key": r["trace_key"], "turn_number": int(r["turn_number"]), "harness": r["harness"],
            "caller": r["caller"], "status": r["status"], "title": r["title"],
            "latency_ms": float(r["latency_ms"]), "cost_usd": float(r["cost_usd"]),
            "prompt_tokens": int(r["prompt_tokens"]), "completion_tokens": int(r["completion_tokens"]),
            "model_id": r["model_id"], "provider": r["provider"],
            "input": _safe_load(r["input_json"], {}), "output": _safe_load(r["output_json"], {}),
            "metrics": _safe_load(r["metrics_json"], {}), "error": r["error"], "created_at": float(r["created_at"]),
        }

    @staticmethod
    def _row_to_session(r: sqlite3.Row) -> Dict[str, Any]:
        return {
            "session_id": r["session_id"], "workflow_name": r["workflow_name"], "harness": r["harness"],
            "status": r["status"], "turn_count": int(r["turn_count"]),
            "reiteration_count": int(r["reiteration_count"]), "llm_call_count": int(r["llm_call_count"]),
            "total_prompt_tokens": int(r["total_prompt_tokens"]), "total_completion_tokens": int(r["total_completion_tokens"]),
            "total_awo_cost_usd": float(r["total_awo_cost_usd"]), "total_latency_ms": float(r["total_latency_ms"]),
            "estimated_monthly_savings_usd": float(r["estimated_monthly_savings_usd"]),
            "measured_cost_delta_pct": float(r["measured_cost_delta_pct"]),
            "measured_latency_delta_pct": float(r["measured_latency_delta_pct"]),
            "started_at": float(r["started_at"]), "updated_at": float(r["updated_at"]),
        }

    def list_sessions(self, *, limit: int = 50, harness: Optional[str] = None, status: Optional[str] = None) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if harness:
            clauses.append("harness = ?")
            params.append(harness)
        if status:
            clauses.append("status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 200)))
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM awo_admin_trace_sessions {where_sql} ORDER BY updated_at DESC LIMIT ?", params).fetchall()
        return [self._row_to_session(r) for r in rows]

    def query_events(
        self, *, trace_key: Optional[str] = None, session_id: Optional[str] = None, harness: Optional[str] = None,
        status: Optional[str] = None, min_cost_usd: Optional[float] = None, limit: int = 200,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if harness:
            clauses.append("harness = ?")
            params.append(harness)
        if status:
            clauses.append("status = ?")
            params.append(status)
        if min_cost_usd is not None:
            clauses.append("cost_usd >= ?")
            params.append(float(min_cost_usd))
        if trace_key:
            if trace_key.endswith("*"):
                clauses.append("trace_key LIKE ?")
                params.append(trace_key[:-1] + "%")
            else:
                clauses.append("trace_key = ?")
                params.append(trace_key)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 1000)))
        with self._lock:
            rows = self._conn.execute(f"SELECT * FROM awo_admin_trace_events {where_sql} ORDER BY id ASC LIMIT ?", params).fetchall()
        return [self._row_to_event(r) for r in rows]

    def get_session_detail(self, session_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            srow = self._conn.execute("SELECT * FROM awo_admin_trace_sessions WHERE session_id = ?", (session_id,)).fetchone()
            erows = self._conn.execute("SELECT * FROM awo_admin_trace_events WHERE session_id = ? ORDER BY id ASC", (session_id,)).fetchall()
        if srow is None and not erows:
            return None
        events = [self._row_to_event(r) for r in erows]
        cost_by_model: Dict[str, float] = {}
        cost_by_key: Dict[str, float] = {}
        latency_by_key: Dict[str, float] = {}
        turns: List[Dict[str, Any]] = []
        iterations: List[Dict[str, Any]] = []

        for ev in events:
            k, m = ev["trace_key"], ev["model_id"]
            if ev["cost_usd"] > 0:
                cost_by_key[k] = round(cost_by_key.get(k, 0.0) + ev["cost_usd"], 8)
                if m:
                    cost_by_model[m] = round(cost_by_model.get(m, 0.0) + ev["cost_usd"], 8)
            latency_by_key[k] = round(latency_by_key.get(k, 0.0) + ev["latency_ms"], 3)
            if k == "mcp.session.start" or k.startswith("mcp.turn."):
                inp, outp = ev["input"], ev["output"]
                turns.append({
                    "event_id": ev["event_id"], "turn_number": ev["turn_number"], "trace_key": k,
                    "phase_in": inp.get("phase_in", ""), "phase_out": outp.get("phase_out", ""),
                    "instruction_completed": outp.get("instruction_completed", ""),
                    "harness_response": inp.get("harness_response", inp),
                    "awo_instruction": outp.get("awo_instruction", outp),
                    "status": ev["status"], "latency_ms": ev["latency_ms"], "error": ev["error"], "created_at": ev["created_at"],
                })
            elif k.startswith("mcp.reiterate.") or k.startswith("gate.verify.") or k == "improvement.wave_delta":
                iterations.append({
                    "event_id": ev["event_id"], "trace_key": k, "title": ev["title"], "status": ev["status"],
                    "latency_ms": ev["latency_ms"], "metrics": ev["metrics"], "output": ev["output"], "created_at": ev["created_at"],
                })

        session_dict = self._row_to_session(srow) if srow is not None else {"session_id": session_id, "workflow_name": session_id, "harness": "unknown", "status": "active"}
        return {
            "session": session_dict,
            "summary": {
                "cost_by_model": cost_by_model, "cost_by_key": cost_by_key,
                "latency_by_key": latency_by_key, "conversation_turns": turns, "iterations": iterations,
            },
            "events": events,
        }

    def delete_session(self, session_id: str) -> bool:
        with self._lock:
            cur1 = self._conn.execute("DELETE FROM awo_admin_trace_events WHERE session_id = ?", (session_id,))
            cur2 = self._conn.execute("DELETE FROM awo_admin_trace_sessions WHERE session_id = ?", (session_id,))
            self._conn.commit()
            return (int(cur1.rowcount or 0) + int(cur2.rowcount or 0)) > 0

    def export_session_jsonl(self, session_id: str) -> str:
        detail = self.get_session_detail(session_id)
        if detail is None:
            return ""
        lines = [json.dumps({"type": "session_summary", **detail["session"]}, ensure_ascii=False)]
        for ev in detail["events"]:
            lines.append(json.dumps({"type": "event", **ev}, ensure_ascii=False))
        return "\n".join(lines) + "\n"

    def close(self) -> None:
        with self._lock:
            self._conn.close()
