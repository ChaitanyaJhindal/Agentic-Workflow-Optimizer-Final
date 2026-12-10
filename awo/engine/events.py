"""Secret-scrubbing event bus for DAG execution, proxy routing, and live streaming."""

from __future__ import annotations

import asyncio
import inspect
import json
import threading
import uuid
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from awo.config import scrub_secrets


class EngineEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    run_id: str
    event_type: str
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    node_id: Optional[str] = None
    payload: Dict[str, Any] = Field(default_factory=dict)


class EventBus:
    """Thread-safe event bus guaranteeing zero raw credentials enter history or callbacks."""

    def __init__(self, extra_secrets: Sequence[str] = (), max_history: int = 2000):
        self._secrets = tuple(extra_secrets)
        self._max_history = max_history
        self._lock = threading.Lock()
        self._history: Dict[str, List[EngineEvent]] = {}
        self._subscribers: List[Callable[[EngineEvent], Any]] = []

    def subscribe(self, callback: Callable[[EngineEvent], Any]) -> None:
        with self._lock:
            self._subscribers.append(callback)

    def emit(
        self,
        run_id: str,
        event_type: str,
        *,
        node_id: Optional[str] = None,
        payload: Optional[Dict[str, Any]] = None,
    ) -> EngineEvent:
        clean_payload = json.loads(
            scrub_secrets(json.dumps(payload or {}, default=str), self._secrets)
        )
        ev = EngineEvent(
            run_id=run_id,
            event_type=event_type,
            node_id=node_id,
            payload=clean_payload,
        )
        with self._lock:
            buf = self._history.setdefault(run_id, [])
            buf.append(ev)
            if len(buf) > self._max_history:
                del buf[: len(buf) - self._max_history]
            subs = list(self._subscribers)

        for cb in subs:
            try:
                res = cb(ev)
                if inspect.isawaitable(res):
                    try:
                        loop = asyncio.get_running_loop()
                        loop.create_task(res)
                    except RuntimeError:
                        pass
            except Exception:
                pass
        return ev

    def history(self, run_id: str) -> List[EngineEvent]:
        with self._lock:
            return list(self._history.get(run_id) or [])
