"""
Cross-process WAL-backed SQLite state store for multi-turn MCP Instructor-Executor sessions.
Shares `awo.sqlite3` safely across stateless HTTP workers and stdio subprocesses.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from awo.config import scrub_secrets


def _scrub_json(obj: Any) -> str:
    return scrub_secrets(json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str))


def _load_json(raw: Optional[str], fallback: Any) -> Any:
    if not raw:
        return fallback
    try:
        return json.loads(raw)
    except Exception:
        return fallback


class LoopStateRecord(BaseModel):
    session_id: str
    workflow_id: str
    provider: str = "groq"
    monthly_run_volume: int = 100_000
    promotion_mode: str = "sandbox_only"
    current_phase: str
    active_step_token: str
    sandbox_workspace_id: str
    graph: Dict[str, Any] = Field(default_factory=dict)
    stats: Dict[str, Any] = Field(default_factory=dict)
    plan: Dict[str, Any] = Field(default_factory=dict)
    waves: List[List[Dict[str, Any]]] = Field(default_factory=list)
    current_wave_idx: int = 0
    field_stats: List[Dict[str, Any]] = Field(default_factory=list)
    remediation_attempts: int = 0
    last_directive: Dict[str, Any] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    created_at: float = 0.0
    updated_at: float = 0.0


class LoopStore:
    """Thread-safe SQLite WAL persistence for stateful AWO optimization loops."""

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
                """CREATE TABLE IF NOT EXISTS awo_loop_sessions (
                    session_id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    provider TEXT NOT NULL,
                    monthly_run_volume INTEGER NOT NULL,
                    promotion_mode TEXT NOT NULL,
                    current_phase TEXT NOT NULL,
                    active_step_token TEXT NOT NULL,
                    sandbox_workspace_id TEXT NOT NULL,
                    graph_json TEXT NOT NULL,
                    stats_json TEXT NOT NULL,
                    plan_json TEXT NOT NULL,
                    waves_json TEXT NOT NULL,
                    current_wave_idx INTEGER NOT NULL,
                    field_stats_json TEXT NOT NULL,
                    remediation_attempts INTEGER NOT NULL,
                    last_directive_json TEXT NOT NULL,
                    metadata_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )"""
            )
            self._conn.execute("CREATE INDEX IF NOT EXISTS idx_loop_updated ON awo_loop_sessions(updated_at DESC)")
            self._conn.commit()

    def _row_to_record(self, row: sqlite3.Row) -> LoopStateRecord:
        return LoopStateRecord(
            session_id=row["session_id"],
            workflow_id=row["workflow_id"],
            provider=row["provider"],
            monthly_run_volume=int(row["monthly_run_volume"]),
            promotion_mode=row["promotion_mode"],
            current_phase=row["current_phase"],
            active_step_token=row["active_step_token"],
            sandbox_workspace_id=row["sandbox_workspace_id"],
            graph=_load_json(row["graph_json"], {}),
            stats=_load_json(row["stats_json"], {}),
            plan=_load_json(row["plan_json"], {}),
            waves=_load_json(row["waves_json"], []),
            current_wave_idx=int(row["current_wave_idx"]),
            field_stats=_load_json(row["field_stats_json"], []),
            remediation_attempts=int(row["remediation_attempts"]),
            last_directive=_load_json(row["last_directive_json"], {}),
            metadata=_load_json(row["metadata_json"], {}),
            created_at=float(row["created_at"]),
            updated_at=float(row["updated_at"]),
        )

    def save(self, record: LoopStateRecord) -> LoopStateRecord:
        now = time.time()
        created = record.created_at or now
        vals = (
            record.session_id,
            scrub_secrets(record.workflow_id),
            record.provider,
            int(record.monthly_run_volume),
            record.promotion_mode,
            record.current_phase,
            record.active_step_token,
            scrub_secrets(record.sandbox_workspace_id),
            _scrub_json(record.graph),
            _scrub_json(record.stats),
            _scrub_json(record.plan),
            _scrub_json(record.waves),
            int(record.current_wave_idx),
            _scrub_json(record.field_stats),
            int(record.remediation_attempts),
            _scrub_json(record.last_directive),
            _scrub_json(record.metadata),
            created,
            now,
        )
        with self._lock:
            self._conn.execute(
                """INSERT INTO awo_loop_sessions (
                    session_id, workflow_id, provider, monthly_run_volume, promotion_mode,
                    current_phase, active_step_token, sandbox_workspace_id, graph_json,
                    stats_json, plan_json, waves_json, current_wave_idx, field_stats_json,
                    remediation_attempts, last_directive_json, metadata_json, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    workflow_id=excluded.workflow_id,
                    provider=excluded.provider,
                    monthly_run_volume=excluded.monthly_run_volume,
                    promotion_mode=excluded.promotion_mode,
                    current_phase=excluded.current_phase,
                    active_step_token=excluded.active_step_token,
                    sandbox_workspace_id=excluded.sandbox_workspace_id,
                    graph_json=excluded.graph_json,
                    stats_json=excluded.stats_json,
                    plan_json=excluded.plan_json,
                    waves_json=excluded.waves_json,
                    current_wave_idx=excluded.current_wave_idx,
                    field_stats_json=excluded.field_stats_json,
                    remediation_attempts=excluded.remediation_attempts,
                    last_directive_json=excluded.last_directive_json,
                    metadata_json=excluded.metadata_json,
                    updated_at=excluded.updated_at""",
                vals,
            )
            self._conn.commit()
            row = self._conn.execute(
                "SELECT * FROM awo_loop_sessions WHERE session_id = ?",
                (record.session_id,),
            ).fetchone()
        return self._row_to_record(row)  # type: ignore[arg-type]

    def get(self, session_id: str) -> Optional[LoopStateRecord]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM awo_loop_sessions WHERE session_id = ?",
                (session_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def close(self) -> None:
        with self._lock:
            self._conn.close()
