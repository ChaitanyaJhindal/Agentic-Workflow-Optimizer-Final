"""
Async/thread-safe ContextVar tracking the active MCP session, agent harness, turn, and DB path.
Allows internal LLM, JEV, compiler, and gate calls to correlate automatically to a session.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Iterator, Optional


@dataclass(frozen=True)
class TraceContext:
    session_id: str = ""
    workflow_name: str = ""
    harness: str = "unknown"
    db_path: Optional[Path] = None
    turn_number: int = 0
    caller: str = ""


_ACTIVE_TRACE_CTX: ContextVar[Optional[TraceContext]] = ContextVar("awo_active_trace_ctx", default=None)
_LAST_HARNESS: ContextVar[str] = ContextVar("awo_last_harness", default="unknown")


def current_trace_context() -> Optional[TraceContext]:
    """Return active trace correlation context if set."""
    return _ACTIVE_TRACE_CTX.get()


def get_active_harness() -> str:
    """Return current harness identifier (`antigravity`, `cursor`, `claude_code`, etc.)."""
    ctx = _ACTIVE_TRACE_CTX.get()
    if ctx is not None and ctx.harness and ctx.harness != "unknown":
        return ctx.harness
    return _LAST_HARNESS.get()


def set_active_harness(harness: str) -> None:
    """Record detected harness on the current execution context."""
    clean = str(harness or "").strip() or "unknown"
    _LAST_HARNESS.set(clean)
    ctx = _ACTIVE_TRACE_CTX.get()
    if ctx is not None and clean != "unknown":
        _ACTIVE_TRACE_CTX.set(replace(ctx, harness=clean))


@contextmanager
def trace_scope(
    *,
    session_id: Optional[str] = None,
    workflow_name: Optional[str] = None,
    harness: Optional[str] = None,
    db_path: Optional[Path] = None,
    turn_number: Optional[int] = None,
    caller: Optional[str] = None,
) -> Iterator[TraceContext]:
    """Bind or refine trace correlation metadata across sync and async call boundaries."""
    prev = _ACTIVE_TRACE_CTX.get()
    base = prev or TraceContext(harness=_LAST_HARNESS.get())
    eff_harness = base.harness
    if harness and harness != "unknown":
        eff_harness = harness
    nxt = TraceContext(
        session_id=session_id if session_id is not None else base.session_id,
        workflow_name=workflow_name if workflow_name is not None else base.workflow_name,
        harness=eff_harness,
        db_path=Path(db_path) if db_path is not None else base.db_path,
        turn_number=int(turn_number) if turn_number is not None else base.turn_number,
        caller=caller if caller is not None else base.caller,
    )
    tok = _ACTIVE_TRACE_CTX.set(nxt)
    try:
        yield nxt
    finally:
        _ACTIVE_TRACE_CTX.reset(tok)
