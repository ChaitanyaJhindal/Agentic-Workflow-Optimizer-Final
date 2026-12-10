"""SQLite durable checkpoint store supporting Human-in-the-Loop (HITL) pause/resume without LangGraph."""

from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class WorkflowRunState(BaseModel):
    run_id: str
    workflow_id: str
    status: Literal["running", "paused", "completed", "failed"] = "running"
    inputs: Dict[str, Any] = Field(default_factory=dict)
    node_outputs: Dict[str, Any] = Field(default_factory=dict)
    completed_nodes: List[str] = Field(default_factory=list)
    paused_at_node: Optional[str] = None
    approval_decisions: Dict[str, Any] = Field(default_factory=dict)
    errors: Dict[str, str] = Field(default_factory=dict)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class CheckpointStore:
    """Thread-safe SQLite store for durable DAG execution checkpoints."""

    def __init__(self, db_path: Path):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dag_checkpoints (
                    run_id TEXT PRIMARY KEY,
                    workflow_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    state_json TEXT NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )
            self._conn.commit()

    def save(self, state: WorkflowRunState) -> None:
        now = time.time()
        raw = state.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO dag_checkpoints(run_id, workflow_id, status, state_json, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status = excluded.status,
                    state_json = excluded.state_json,
                    updated_at = excluded.updated_at
                """,
                (state.run_id, state.workflow_id, state.status, raw, now),
            )
            self._conn.commit()

    def load(self, run_id: str) -> Optional[WorkflowRunState]:
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM dag_checkpoints WHERE run_id = ?",
                (run_id,),
            ).fetchone()
        if row is None:
            return None
        return WorkflowRunState.model_validate_json(row[0])

    def approve(self, run_id: str, node_id: str, decision: Dict[str, Any]) -> WorkflowRunState:
        state = self.load(run_id)
        if state is None:
            raise KeyError(f"No checkpoint found for run_id='{run_id}'.")
        state.approval_decisions[node_id] = decision
        if state.paused_at_node == node_id:
            state.paused_at_node = None
        state.status = "running"
        self.save(state)
        return state

    def list_runs(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._lock:
            if status:
                rows = self._conn.execute(
                    "SELECT run_id, workflow_id, status, updated_at FROM dag_checkpoints WHERE status = ? ORDER BY updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT run_id, workflow_id, status, updated_at FROM dag_checkpoints ORDER BY updated_at DESC"
                ).fetchall()
        return [
            {"run_id": r[0], "workflow_id": r[1], "status": r[2], "updated_at": r[3]}
            for r in rows
        ]

    def close(self) -> None:
        with self._lock:
            self._conn.close()
