"""
Agentic Workplace FastAPI Application & Live WebSocket Server.
Strictly localhost-restricted visual/control integration layer over the existing
Python optimization engine (`SandboxExperimentRunner` & fixed historical baselines).
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from typing import Any, Optional

from fastapi import Depends, FastAPI, HTTPException, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import admin_traces_router, agents_router, enterprise_router, experiments_router, reports_router, workflows_router
from api.services.artifact_service import ArtifactService, validate_safe_id
from api.services.enterprise_service import is_authorized_awo_key, require_enterprise_api_key
from api.services.event_service import EventService
from api.services.experiment_service import ExperimentService
from awo.config import AWOSettings
from awo.engine.activity_log import ActivityLog
from awo.mcp.http_transport import handle_mcp_jsonrpc, mcp_endpoint_info


def create_app(
    *,
    project_root: Optional[Path] = None,
    custom_runner_factory: Optional[Any] = None,
) -> FastAPI:
    app = FastAPI(
        title="Agentic Workplace API",
        description="Localhost FastAPI & WebSocket bridge for Agentic Workflow Optimizer",
        version="1.0.0",
    )

    cors_origins = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:4173",
        "http://127.0.0.1:4173",
    ]
    extra_cors = os.getenv("AWO_CORS_ORIGINS", "").strip()
    if extra_cors:
        cors_origins.extend(o.strip().rstrip("/") for o in extra_cors.split(",") if o.strip())
    allow_cloud = bool(os.getenv("RENDER", "").strip() or os.getenv("K_SERVICE", "").strip() or os.getenv("AWO_ALLOW_RENDER_CORS", "").strip() == "1")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_origin_regex=r"https://.*\.(?:onrender\.com|run\.app)" if allow_cloud else None,
        allow_credentials=True,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["*"],
        expose_headers=["X-AWO-Cache", "X-AWO-Model-Routed", "X-AWO-Saved-USD"],
    )

    artifact_service = ArtifactService(project_root=project_root)
    event_service = EventService(key_mgr=artifact_service.key_mgr)
    experiment_service = ExperimentService(
        artifact_service=artifact_service,
        event_service=event_service,
    )

    app.state.artifact_service = artifact_service
    app.state.event_service = event_service
    app.state.experiment_service = experiment_service
    app.state.custom_runner_factory = custom_runner_factory
    app.state.explicit_project_root = project_root is not None

    @app.api_route("/api/health", methods=["GET", "HEAD"])
    @app.api_route("/health", methods=["GET", "HEAD"])
    def health_check() -> dict[str, str]:
        return {"status": "ok", "service": "agentic-workplace-api"}

    app.include_router(workflows_router)
    app.include_router(agents_router)
    app.include_router(experiments_router)
    app.include_router(reports_router)
    app.include_router(enterprise_router)
    app.include_router(admin_traces_router)

    @app.get("/mcp", dependencies=[Depends(require_enterprise_api_key)])
    def mcp_discovery(request: Request) -> dict[str, Any]:
        return mcp_endpoint_info(str(request.base_url).rstrip("/"))

    @app.post("/mcp", dependencies=[Depends(require_enterprise_api_key)])
    async def mcp_jsonrpc(request: Request) -> Response:
        import json as _json

        try:
            body = await request.json()
        except Exception:
            body = {}
        mcp_db = (
            AWOSettings.from_env(storage_dir=Path(artifact_service.project_root) / ".awo_data").resolved_db_path()
            if getattr(app.state, "explicit_project_root", False)
            else None
        )
        client_meta = {
            "user_agent": request.headers.get("user-agent", ""),
            "mcp_client": request.headers.get("x-awo-harness", "") or request.headers.get("x-mcp-client", ""),
        }
        status, rpc_resp = await handle_mcp_jsonrpc(body, default_db_path=mcp_db, client_meta=client_meta)
        if rpc_resp is None:
            return Response(status_code=status)
        return Response(content=_json.dumps(rpc_resp), status_code=status, media_type="application/json")

    @app.websocket("/ws/experiments/{experiment_id}")
    async def experiment_events_ws(websocket: WebSocket, experiment_id: str) -> None:
        try:
            exp_id = validate_safe_id(experiment_id, "experiment_id")
        except ValueError:
            await websocket.close(code=1008)
            return

        event_service.bind_event_loop(asyncio.get_running_loop())
        await websocket.accept()
        queue = event_service.subscribe(exp_id)
        try:
            # Replay recorded events on connect/reconnect cleanly
            for past_ev in event_service.get_history(exp_id):
                await websocket.send_json(past_ev)

            while True:
                try:
                    ev = await asyncio.wait_for(queue.get(), timeout=20.0)
                    await websocket.send_json(ev)
                except asyncio.TimeoutError:
                    await websocket.send_json({
                        "event_id": "heartbeat",
                        "experiment_id": exp_id,
                        "timestamp": "",
                        "event_type": "heartbeat",
                        "agent_id": None,
                        "payload": {},
                    })
        except WebSocketDisconnect:
            pass
        finally:
            event_service.unsubscribe(exp_id, queue)

    @app.websocket("/ws/enterprise")
    async def enterprise_activity_ws(websocket: WebSocket) -> None:
        token = (
            websocket.headers.get("x-awo-api-key", "").strip()
            or websocket.query_params.get("api_key", "").strip()
            or (websocket.headers.get("authorization", "")[7:].strip() if websocket.headers.get("authorization", "").lower().startswith("bearer ") else "")
        )
        if not is_authorized_awo_key(token):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        if getattr(app.state, "explicit_project_root", False):
            cfg = AWOSettings.from_env(storage_dir=Path(artifact_service.project_root) / ".awo_data")
        else:
            cfg = AWOSettings.from_env()
        log = ActivityLog(cfg.resolved_db_path())
        last_id = 0
        hb_ticks = 0
        try:
            initial = log.recent(limit=40)
            for ev in initial:
                last_id = max(last_id, int(ev.get("id") or 0))
                await websocket.send_json(ev)
            while True:
                await asyncio.sleep(0.35)
                hb_ticks += 1
                fresh = log.recent(limit=50, since_id=last_id)
                for ev in fresh:
                    last_id = max(last_id, int(ev.get("id") or 0))
                    await websocket.send_json(ev)
                if hb_ticks >= 55:
                    hb_ticks = 0
                    await websocket.send_json({"event_type": "heartbeat", "id": last_id})
        except WebSocketDisconnect:
            pass
        finally:
            log.close()

    dist_dir = Path(os.getenv("AWO_FRONTEND_DIST_DIR", str(Path(__file__).resolve().parent.parent / "frontend" / "dist"))).resolve()
    index_html = dist_dir / "index.html"
    if index_html.is_file():
        assets_dir = dist_dir / "assets"
        if assets_dir.is_dir():
            app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="frontend-assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def serve_spa(full_path: str) -> FileResponse:
            clean = full_path.lstrip("/")
            if clean == "api" or clean.startswith(("api/", "mcp", "ws/", "health", "docs", "redoc", "openapi.json")):
                raise HTTPException(status_code=404, detail="Not Found")
            if clean:
                cand = (dist_dir / clean).resolve()
                if cand.is_file() and cand.is_relative_to(dist_dir):
                    return FileResponse(cand)
            return FileResponse(index_html)

    return app


app = create_app()
