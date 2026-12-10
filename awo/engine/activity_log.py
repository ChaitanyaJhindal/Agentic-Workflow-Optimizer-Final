"""
Cross-process WAL-backed SQLite Activity Stream for AWO v2.1 Live Visual UI.
Receives events from Drop UI, MCP tools (external coding agents), Live Proxy API,
CLI runs, and GitHub PR Linter, automatically scrubbing secrets before persistence.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from awo.config import AWOSettings, scrub_secrets


class ActivityLog:
    """Thread-safe, WAL-mode SQLite store for real-time optimization telemetry."""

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
                """
                CREATE TABLE IF NOT EXISTS awo_activity_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    source TEXT NOT NULL,
                    stage TEXT NOT NULL,
                    status TEXT NOT NULL,
                    title TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_act_session ON awo_activity_events(session_id, id)"
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_act_source ON awo_activity_events(source, id)"
            )
            self._conn.commit()

    def emit(
        self,
        session_id: str,
        source: str,
        stage: str,
        status: str,
        title: str,
        detail: str = "",
        metrics: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Persist a secret-scrubbed event row and return its normalized dictionary."""
        eid = f"evt_{uuid.uuid4().hex[:12]}"
        ts = time.time()
        clean_title = scrub_secrets(str(title))
        clean_detail = scrub_secrets(str(detail))
        metrics_raw = json.dumps(metrics or {}, ensure_ascii=False, separators=(",", ":"), default=str)
        clean_metrics_raw = scrub_secrets(metrics_raw)
        try:
            clean_metrics = json.loads(clean_metrics_raw)
        except Exception:
            clean_metrics = {}

        with self._lock:
            cur = self._conn.execute(
                """
                INSERT INTO awo_activity_events
                (event_id, session_id, source, stage, status, title, detail, metrics_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, session_id, source, stage, status, clean_title, clean_detail, clean_metrics_raw, ts),
            )
            row_id = int(cur.lastrowid or 0)
            self._conn.commit()

        return {
            "id": row_id,
            "event_id": eid,
            "session_id": session_id,
            "source": source,
            "stage": stage,
            "status": status,
            "title": clean_title,
            "detail": clean_detail,
            "metrics": clean_metrics,
            "created_at": ts,
        }

    def recent(
        self,
        *,
        limit: int = 60,
        since_id: int = 0,
        session_id: Optional[str] = None,
        source: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Query events ordered chronologically ascending (optionally since `since_id`)."""
        clauses: List[str] = []
        params: List[Any] = []
        if since_id > 0:
            clauses.append("id > ?")
            params.append(int(since_id))
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        if source:
            clauses.append("source = ?")
            params.append(source)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        order = "ASC" if since_id > 0 else "DESC"
        params.append(max(1, min(int(limit), 500)))

        with self._lock:
            rows = self._conn.execute(
                f"SELECT * FROM awo_activity_events {where_sql} ORDER BY id {order} LIMIT ?",
                params,
            ).fetchall()

        if since_id <= 0:
            rows = list(reversed(rows))

        out: List[Dict[str, Any]] = []
        for r in rows:
            try:
                parsed_metrics = json.loads(r["metrics_json"])
            except Exception:
                parsed_metrics = {}
            out.append({
                "id": int(r["id"]),
                "event_id": r["event_id"],
                "session_id": r["session_id"],
                "source": r["source"],
                "stage": r["stage"],
                "status": r["status"],
                "title": r["title"],
                "detail": r["detail"],
                "metrics": parsed_metrics,
                "created_at": float(r["created_at"]),
            })
        return out

    def prune(self, max_rows: int = 500) -> int:
        """Retain only the newest `max_rows` activity rows cleanly."""
        keep = max(10, int(max_rows))
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM awo_activity_events WHERE id NOT IN "
                "(SELECT id FROM awo_activity_events ORDER BY id DESC LIMIT ?)",
                (keep,),
            )
            deleted = int(cur.rowcount or 0)
            self._conn.commit()
        return deleted

    def close(self) -> None:
        with self._lock:
            self._conn.close()


def emit_activity(
    *,
    db_path: Optional[Path] = None,
    session_id: str,
    source: str,
    stage: str,
    status: str,
    title: str,
    detail: str = "",
    metrics: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Best-effort singleton helper to emit an activity event without crashing callers."""
    if os.environ.get("AWO_ACTIVITY_DISABLE", "").strip() == "1":
        return None
    try:
        target_db = Path(db_path) if db_path is not None else AWOSettings.from_env().resolved_db_path()
        log = ActivityLog(target_db)
        try:
            return log.emit(session_id, source, stage, status, title, detail=detail, metrics=metrics)
        finally:
            log.close()
    except Exception:
        return None
