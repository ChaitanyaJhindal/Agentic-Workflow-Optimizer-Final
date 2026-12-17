"""
Admin-Only Traceability REST API (`/api/v2/admin/traces/*`).
Protected unconditionally by `require_admin_key` (`AWO_ADMIN_KEY`, fail-closed 403).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response

from api.services.enterprise_service import require_admin_key
from awo.config import AWOSettings
from awo.tracing import TRACE_KEY_CATALOG, AdminTraceStore

router = APIRouter(
    prefix="/api/v2/admin/traces",
    tags=["admin-traces"],
    dependencies=[Depends(require_admin_key)],
)


def _resolve_trace_db(request: Request) -> Path:
    if getattr(request.app.state, "explicit_project_root", False):
        art = getattr(request.app.state, "artifact_service", None)
        if art is not None and getattr(art, "project_root", None):
            return AWOSettings.from_env(storage_dir=Path(art.project_root) / ".awo_data").resolved_db_path()
    return AWOSettings.from_env().resolved_db_path()


@router.get("/keys")
def get_trace_key_catalog() -> Dict[str, Any]:
    """Return the complete catalog of human-readable admin `trace_key` definitions."""
    return {"keys": TRACE_KEY_CATALOG}


@router.get("/sessions")
def list_trace_sessions(
    request: Request,
    harness: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
) -> Dict[str, Any]:
    store = AdminTraceStore(_resolve_trace_db(request))
    try:
        sessions = store.list_sessions(limit=limit, harness=harness, status=status)
        return {"sessions": sessions, "count": len(sessions)}
    finally:
        store.close()


@router.get("/sessions/{session_id}")
def get_trace_session_detail(session_id: str, request: Request) -> Dict[str, Any]:
    store = AdminTraceStore(_resolve_trace_db(request))
    try:
        detail = store.get_session_detail(session_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Trace session '{session_id}' not found.")
        return detail
    finally:
        store.close()


@router.get("/sessions/{session_id}/export")
def export_trace_session_jsonl(session_id: str, request: Request) -> Response:
    store = AdminTraceStore(_resolve_trace_db(request))
    try:
        detail = store.get_session_detail(session_id)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Trace session '{session_id}' not found.")
        payload = store.export_session_jsonl(session_id)
        return Response(
            content=payload,
            media_type="application/x-ndjson",
            headers={"Content-Disposition": f'attachment; filename="{session_id}_traces.jsonl"'},
        )
    finally:
        store.close()


@router.get("/events")
def query_trace_events(
    request: Request,
    trace_key: Optional[str] = Query(default=None),
    session_id: Optional[str] = Query(default=None),
    harness: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    min_cost_usd: Optional[float] = Query(default=None, ge=0.0),
    limit: int = Query(default=200, ge=1, le=1000),
) -> Dict[str, Any]:
    store = AdminTraceStore(_resolve_trace_db(request))
    try:
        events = store.query_events(
            trace_key=trace_key,
            session_id=session_id,
            harness=harness,
            status=status,
            min_cost_usd=min_cost_usd,
            limit=limit,
        )
        return {"events": events, "count": len(events)}
    finally:
        store.close()


@router.delete("/sessions/{session_id}")
def delete_trace_session(session_id: str, request: Request) -> Dict[str, Any]:
    store = AdminTraceStore(_resolve_trace_db(request))
    try:
        deleted = store.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Trace session '{session_id}' not found.")
        return {"deleted": True, "session_id": session_id}
    finally:
        store.close()
