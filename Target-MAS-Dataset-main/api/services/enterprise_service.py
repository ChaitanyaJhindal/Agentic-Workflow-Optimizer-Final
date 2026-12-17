"""
Enterprise Service Helpers for AWO v2.1 API Control Plane:
- Safe multipart + ZIP upload extraction (with zip-slip/binary protection)
- External AI Coding Agent SKILL.md & MCP config bundle generation
- Embedded OpenAI-compatible Live Proxy completion engine (dry-run + live upstream)
"""

from __future__ import annotations

import hmac
import io
import os
import sys
import time
import uuid
import zipfile
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi import HTTPException, Request, UploadFile

from awo.billing.savings_ledger import SavingsLedger
from awo.config import AWOSettings
from awo.engine.activity_log import emit_activity
from awo.engine.session_store import record_proxy_session_call
from awo.tracing import record_proxy_trace
from awo.gateway.proxy import ChatCompletionRequest, _choose_routed_model
from awo.ingestion.shared import SKIP_DIRS
from awo.providers.base import (
    LLMRequest,
    LLMResponse,
    ProviderError,
    UsageMetrics,
    create_provider,
    estimate_cost_usd,
    estimate_messages_tokens,
)
from awo.providers.cache import TwoTierSemanticCache

_MAX_UPLOAD_FILES = 500
_MAX_UPLOAD_BYTES = 25 * 1024 * 1024


def infer_workflow_id_from_files(
    files_map: Dict[str, str],
    raw_filenames: Sequence[str] = (),
) -> str:
    """Derive a clean human-readable codebase/workflow identifier from uploaded filenames."""
    clean_slug = lambda s: "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in s.strip()).strip("_")
    zips = [n for n in raw_filenames if str(n).lower().endswith(".zip")]
    if len(zips) == 1:
        stem = clean_slug(Path(zips[0]).stem)
        if stem:
            return stem[:48]
    keys = [str(k).replace("\\", "/").strip("/") for k in files_map.keys() if str(k).strip("/")]
    top_dirs = {k.split("/")[0] for k in keys if "/" in k}
    if len(top_dirs) == 1:
        folder = clean_slug(next(iter(top_dirs)))
        if folder and folder not in ("zip", "src", "app"):
            return folder[:48]
    if len(keys) == 1:
        stem = clean_slug(Path(keys[0]).stem)
        if stem:
            return stem[:48]
    for k in keys:
        stem = clean_slug(Path(k).stem)
        if stem:
            return stem[:48]
    return "uploaded_codebase"


def _infer_upload_kind(rel_path: str) -> str:
    low = rel_path.lower()
    suf = Path(low).suffix
    if suf in (".csv", ".jsonl", ".ndjson", ".sqlite", ".sqlite3", ".db"):
        return "trace"
    if suf == ".json" and any(t in low for t in ("trace", "span", "log", "otel")):
        return "trace"
    if suf in (".yaml", ".yml", ".toml", ".md", ".txt", ".prompt", ".jinja", ".j2"):
        return "prompt"
    if suf == ".ipynb":
        return "notebook"
    return "code"


async def extract_uploaded_files(
    files: Sequence[UploadFile],
) -> Tuple[Dict[str, str], List[Dict[str, Any]]]:
    """Decode uploaded text files and safely unpack `.zip` archives into `{rel_path: content}`."""
    files_map: Dict[str, str] = {}
    manifest: List[Dict[str, Any]] = []
    total_bytes = 0

    for upload in files:
        raw_name = (upload.filename or "uploaded_file.txt").replace("\\", "/")
        raw_bytes = await upload.read()
        if raw_name.lower().endswith(".zip"):
            try:
                zf_ctx = zipfile.ZipFile(io.BytesIO(raw_bytes), "r")
            except zipfile.BadZipFile as exc:
                raise HTTPException(status_code=400, detail=f"Invalid ZIP archive '{raw_name}': {exc}") from exc
            with zf_ctx as zf:
                for info in zf.infolist():
                    if info.is_dir():
                        continue
                    z_name = info.filename.replace("\\", "/")
                    posix = PurePosixPath(z_name)
                    if z_name.startswith("/") or ":" in z_name or ".." in posix.parts:
                        raise HTTPException(status_code=400, detail=f"Unsafe zip member path '{info.filename}'.")
                    if any(part in SKIP_DIRS for part in posix.parts):
                        continue
                    total_bytes += max(0, int(info.file_size))
                    if len(files_map) + 1 > _MAX_UPLOAD_FILES or total_bytes > _MAX_UPLOAD_BYTES:
                        raise HTTPException(status_code=400, detail="Uploaded bundle exceeds max 500 files / 25 MB limit.")
                    data = zf.read(info.filename)
                    if b"\x00" in data:
                        continue
                    rel_clean = "/".join(posix.parts)
                    text = data.decode("utf-8", errors="replace")
                    files_map[rel_clean] = text
                    manifest.append({"file_path": rel_clean, "bytes": len(data), "kind": _infer_upload_kind(rel_clean)})
            continue

        posix = PurePosixPath(raw_name)
        if raw_name.startswith("/") or ":" in raw_name or ".." in posix.parts:
            raise HTTPException(status_code=400, detail=f"Unsafe file path '{raw_name}'.")
        if any(part in SKIP_DIRS for part in posix.parts):
            continue
        total_bytes += len(raw_bytes)
        if len(files_map) + 1 > _MAX_UPLOAD_FILES or total_bytes > _MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=400, detail="Uploaded files exceed max 500 files / 25 MB limit.")
        if b"\x00" in raw_bytes:
            continue
        rel_clean = "/".join(posix.parts)
        text = raw_bytes.decode("utf-8", errors="replace")
        files_map[rel_clean] = text
        manifest.append({"file_path": rel_clean, "bytes": len(raw_bytes), "kind": _infer_upload_kind(rel_clean)})

    if not files_map:
        raise HTTPException(status_code=400, detail="No readable source, prompt, or trace text files found in upload.")
    return files_map, manifest


def _extract_bearer_or_header_key(header_auth: str, header_x_key: str, query_key: str = "") -> str:
    if header_x_key.strip():
        return header_x_key.strip()
    if header_auth.lower().startswith("bearer "):
        return header_auth[7:].strip()
    return query_key.strip()


def expected_awo_api_key() -> str:
    env_val = os.getenv("AWO_API_KEY", "").strip()
    if env_val and not env_val.startswith("your_"):
        return env_val
    if os.getenv("AWO_SKIP_DOTENV", "").strip() == "1":
        return ""
    cfg_key = AWOSettings.from_env().awo_api_key
    raw = cfg_key.get_secret_value().strip() if cfg_key else ""
    return "" if raw.startswith("your_") else raw


def is_authorized_awo_key(provided: str) -> bool:
    expected = expected_awo_api_key()
    if not expected:
        return True
    return bool(provided) and hmac.compare_digest(provided, expected)


def require_enterprise_api_key(request: Request) -> None:
    """Enforce optional `AWO_API_KEY` via `X-AWO-API-Key`, `Authorization: Bearer`, or `?api_key=`."""
    if not expected_awo_api_key():
        return
    provided = _extract_bearer_or_header_key(
        request.headers.get("authorization", ""),
        request.headers.get("x-awo-api-key", ""),
        request.query_params.get("api_key", ""),
    )
    if not is_authorized_awo_key(provided):
        raise HTTPException(
            status_code=401,
            detail="Missing or invalid AWO API key (pass Authorization: Bearer <key> or X-AWO-API-Key).",
        )


def expected_awo_admin_key() -> str:
    env_val = os.getenv("AWO_ADMIN_KEY", "").strip()
    if env_val and not env_val.startswith("your_"):
        return env_val
    if os.getenv("AWO_SKIP_DOTENV", "").strip() == "1":
        return ""
    cfg_key = AWOSettings.from_env().awo_admin_key
    raw = cfg_key.get_secret_value().strip() if cfg_key else ""
    return "" if raw.startswith("your_") else raw


def require_admin_key(request: Request) -> None:
    """Fail-closed admin guard (`AWO_ADMIN_KEY`) for internal trace endpoints."""
    expected = expected_awo_admin_key()
    if not expected:
        if (
            os.getenv("AWO_ADMIN_LOCAL_DEV", "").strip() == "1"
            and request.client
            and request.client.host in ("127.0.0.1", "::1", "localhost")
        ):
            return
        raise HTTPException(status_code=403, detail="Admin tracing requires AWO_ADMIN_KEY.")
    provided = _extract_bearer_or_header_key(
        request.headers.get("authorization", ""),
        request.headers.get("x-awo-admin-key", ""),
        request.query_params.get("admin_key", ""),
    )
    if not provided or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="Forbidden: valid X-AWO-Admin-Key required.")


def build_skill_and_mcp_bundle(
    repo_root: Path,
    *,
    public_url: str = "",
    auth_required: Optional[bool] = None,
) -> Dict[str, Any]:
    """Return SKILL.md + Remote HTTP MCP configs + Local Stdio MCP configs."""
    skill_path = repo_root / "skills" / "awo-optimize" / "SKILL.md"
    skill_md = skill_path.read_text(encoding="utf-8", errors="replace") if skill_path.is_file() else ""

    venv_win = repo_root / ".venv" / "Scripts" / "python.exe"
    venv_nix = repo_root / ".venv" / "bin" / "python"
    py_exe = str(venv_win if venv_win.is_file() else (venv_nix if venv_nix.is_file() else Path(sys.executable)))

    stdio_entry = {
        "command": py_exe,
        "args": ["-m", "awo", "mcp"],
        "env": {"PYTHONPATH": str(repo_root)},
    }
    configs = {
        "antigravity": {"mcpServers": {"awo-optimizer": stdio_entry}},
        "cursor": {"mcpServers": {"awo-optimizer": stdio_entry}},
        "claude_code": {"mcpServers": {"awo-optimizer": stdio_entry}},
        "windsurf": {"mcpServers": {"awo-optimizer": stdio_entry}},
    }

    base_url = public_url.rstrip("/") or "http://127.0.0.1:8000"
    remote_url = f"{base_url}/mcp"
    need_auth = auth_required if auth_required is not None else bool(expected_awo_api_key())
    remote_entry: Dict[str, Any] = {"url": remote_url}
    if need_auth:
        remote_entry["headers"] = {"Authorization": "Bearer <YOUR_AWO_API_KEY>"}
    remote_configs = {
        "antigravity": {"mcpServers": {"awo-optimizer-remote": remote_entry}},
        "cursor": {"mcpServers": {"awo-optimizer-remote": remote_entry}},
        "claude_code": {"mcpServers": {"awo-optimizer-remote": {"type": "http", **remote_entry}}},
        "windsurf": {
            "mcpServers": {
                "awo-optimizer-remote": {
                    "serverUrl": remote_url,
                    **({"headers": remote_entry["headers"]} if need_auth else {}),
                }
            }
        },
    }

    return {
        "skill_name": "awo-optimize",
        "version": "2.1.0",
        "repo_root": str(repo_root),
        "python_executable": py_exe,
        "remote_mcp_url": remote_url,
        "auth_required": need_auth,
        "skill_markdown": skill_md,
        "remote_mcp_configs": remote_configs,
        "mcp_configs": configs,
        "mcp_tools": [
            {"name": "awo_begin_optimization", "role": "Start stateful closed-loop optimization and get first local inspection instruction"},
            {"name": "awo_submit_observation", "role": "Submit compact local observation or sandbox verification results to receive next directive"},
            {"name": "awo_get_session_status", "role": "Inspect current phase and resume active optimization directive"},
            {"name": "awo_abort_session", "role": "Abort an optimization loop and clean up temporary sandbox state"},
            {"name": "awo_get_savings_report", "role": "SHA-256 verified savings & gain-share audit report"},
        ],
        "cli_commands": [
            "awo drop <repo_or_zip> --traces <traces> --diff",
            "awo query <traces> --recipe cost_pareto",
            "awo mcp",
            "awo proxy --host 127.0.0.1 --port 8100",
        ],
    }


async def handle_embedded_proxy_completion(
    payload: ChatCompletionRequest,
    *,
    settings: AWOSettings,
    cache: TwoTierSemanticCache,
    ledger: SavingsLedger,
    db_path: Path,
    tenant_id: str,
    workflow_id: str,
    policy: str,
    simulate: bool,
    agent_id: Optional[str] = None,
) -> Tuple[Dict[str, Any], Dict[str, str]]:
    """Execute embedded `/api/v2/proxy/v1/chat/completions` with real cache, routing, and ledger."""
    eff_prov = "openrouter" if settings.llm_provider == "auto" else settings.llm_provider
    prompt_preview = " ".join(str(m.get("content") or "") for m in payload.messages)[:240]
    req = LLMRequest(
        messages=payload.messages,
        model=payload.model,
        temperature=payload.temperature,
        max_tokens=payload.max_tokens,
        tools=payload.tools,
        response_format=payload.response_format,
        tenant_id=tenant_id,
    )
    prefix_hit = cache.record_prefix_observation(payload.messages)

    if policy != "passthrough":
        cached_resp = cache.lookup(req, payload.model)
        if cached_resp is not None:
            baseline_cost = estimate_cost_usd(
                payload.model,
                cached_resp.usage.prompt_tokens,
                cached_resp.usage.completion_tokens,
            )
            sav_entry = ledger.record_saving(
                tenant_id=tenant_id,
                workflow_id=workflow_id,
                mechanism=f"cache_{cached_resp.cache_tier or 'exact'}",
                model_requested=payload.model,
                model_routed=payload.model,
                tokens_saved=cached_resp.usage.total_tokens,
                baseline_cost_usd=baseline_cost,
                optimized_cost_usd=0.0,
            )
            emit_activity(
                db_path=db_path,
                session_id=workflow_id,
                source="proxy_api",
                stage="proxy_cache",
                status="completed",
                title=f"Proxy Cache HIT ({payload.model})",
                detail=f"tenant={tenant_id} simulate={simulate}",
                metrics={"saved_usd": round(sav_entry.saved_usd, 6), "tokens_saved": cached_resp.usage.total_tokens},
            )
            record_proxy_session_call(
                db_path=db_path,
                workflow_id=workflow_id,
                requested_model=payload.model,
                routed_model=payload.model,
                cache_status=f"HIT-{cached_resp.cache_tier or 'exact'}",
                latency_ms=0.5,
                prompt_tokens=cached_resp.usage.prompt_tokens,
                completion_tokens=cached_resp.usage.completion_tokens,
                baseline_cost_usd=baseline_cost,
                optimized_cost_usd=0.0,
                saved_usd=sav_entry.saved_usd,
                provider=eff_prov,
                agent_id=agent_id,
                prompt_preview=prompt_preview,
                response_preview=cached_resp.content,
            )
            record_proxy_trace(
                workflow_id=workflow_id,
                requested_model=payload.model,
                routed_model=payload.model,
                cache_status=f"HIT-{cached_resp.cache_tier or 'exact'}",
                latency_ms=0.5,
                prompt_tokens=cached_resp.usage.prompt_tokens,
                completion_tokens=cached_resp.usage.completion_tokens,
                baseline_cost_usd=baseline_cost,
                optimized_cost_usd=0.0,
                saved_usd=sav_entry.saved_usd,
                provider=eff_prov,
                route_reason="cache_hit",
                db_path=db_path,
            )
            headers = {
                "X-AWO-Cache": f"HIT-{cached_resp.cache_tier or 'exact'}",
                "X-AWO-Model-Routed": payload.model,
                "X-AWO-Saved-USD": f"{sav_entry.saved_usd:.8f}",
            }
            body = {
                "id": cached_resp.raw_id or f"chatcmpl-{uuid.uuid4().hex[:10]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": cached_resp.model,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": cached_resp.content}, "finish_reason": cached_resp.finish_reason}],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                "awo_metadata": {"cached": True, "cache_tier": cached_resp.cache_tier, "prefix_hit": prefix_hit, "saved_usd": sav_entry.saved_usd, "simulate": simulate},
            }
            return body, headers

    routed_model, route_reason = _choose_routed_model(
        payload.model,
        payload.messages,
        provider_name=eff_prov,
        policy=policy,
        has_tools=bool(payload.tools),
    )
    req.model = routed_model

    if simulate:
        p_tok = max(24, estimate_messages_tokens(payload.messages))
        c_tok = 36
        opt_cost = estimate_cost_usd(routed_model, p_tok, c_tok)
        upstream_resp = LLMResponse(
            raw_id=f"dryrun-{uuid.uuid4().hex[:10]}",
            provider=eff_prov,
            model=routed_model,
            content=f"[AWO Dry-Run] Processed via {routed_model} ({route_reason}).",
            finish_reason="stop",
            usage=UsageMetrics(prompt_tokens=p_tok, completion_tokens=c_tok, total_tokens=p_tok + c_tok, estimated_cost_usd=opt_cost),
            latency_ms=35.0,
        )
    else:
        prov = create_provider(settings)
        try:
            upstream_resp = await prov.complete(req)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc
        finally:
            await prov.aclose()

    if policy != "passthrough":
        cache.store(req.model_copy(update={"model": payload.model}), payload.model, upstream_resp)

    baseline_cost = estimate_cost_usd(payload.model, upstream_resp.usage.prompt_tokens, upstream_resp.usage.completion_tokens)
    opt_cost = upstream_resp.usage.estimated_cost_usd
    saved_usd = max(0.0, baseline_cost - opt_cost)
    if routed_model != payload.model or saved_usd > 0:
        ledger.record_saving(
            tenant_id=tenant_id,
            workflow_id=workflow_id,
            mechanism="model_routing" if routed_model != payload.model else "prefix_discount",
            model_requested=payload.model,
            model_routed=routed_model,
            tokens_saved=0,
            baseline_cost_usd=baseline_cost,
            optimized_cost_usd=opt_cost,
        )

    emit_activity(
        db_path=db_path,
        session_id=workflow_id,
        source="proxy_api",
        stage="proxy_route",
        status="completed",
        title=f"Proxy Route {payload.model} -> {routed_model}",
        detail=f"{route_reason} simulate={simulate}",
        metrics={"saved_usd": round(saved_usd, 6), "baseline_cost_usd": round(baseline_cost, 6)},
    )
    record_proxy_session_call(
        db_path=db_path,
        workflow_id=workflow_id,
        requested_model=payload.model,
        routed_model=routed_model,
        cache_status="MISS",
        latency_ms=upstream_resp.latency_ms,
        prompt_tokens=upstream_resp.usage.prompt_tokens,
        completion_tokens=upstream_resp.usage.completion_tokens,
        baseline_cost_usd=baseline_cost,
        optimized_cost_usd=opt_cost,
        saved_usd=saved_usd,
        provider=eff_prov,
        agent_id=agent_id,
        route_reason=route_reason,
        prompt_preview=prompt_preview,
        response_preview=upstream_resp.content,
    )
    record_proxy_trace(
        workflow_id=workflow_id,
        requested_model=payload.model,
        routed_model=routed_model,
        cache_status="MISS",
        latency_ms=upstream_resp.latency_ms,
        prompt_tokens=upstream_resp.usage.prompt_tokens,
        completion_tokens=upstream_resp.usage.completion_tokens,
        baseline_cost_usd=baseline_cost,
        optimized_cost_usd=opt_cost,
        saved_usd=saved_usd,
        provider=eff_prov,
        route_reason=route_reason,
        db_path=db_path,
    )
    headers = {
        "X-AWO-Cache": "MISS",
        "X-AWO-Model-Routed": routed_model,
        "X-AWO-Saved-USD": f"{saved_usd:.8f}",
    }
    body = {
        "id": upstream_resp.raw_id or f"chatcmpl-{uuid.uuid4().hex[:10]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": upstream_resp.model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": upstream_resp.content}, "finish_reason": upstream_resp.finish_reason}],
        "usage": {
            "prompt_tokens": upstream_resp.usage.prompt_tokens,
            "completion_tokens": upstream_resp.usage.completion_tokens,
            "total_tokens": upstream_resp.usage.total_tokens,
        },
        "awo_metadata": {
            "cached": False,
            "route_reason": route_reason,
            "routed_model": routed_model,
            "prefix_hit": prefix_hit,
            "baseline_cost_usd": baseline_cost,
            "optimized_cost_usd": opt_cost,
            "saved_usd": round(saved_usd, 8),
            "simulate": simulate,
        },
    }
    return body, headers
