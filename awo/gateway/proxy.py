"""
Drop-in OpenAI-Compatible Production Proxy Gateway (`/v1/chat/completions`):
Any enterprise Python/TS app using OpenAI/Groq/Vercel/LangGraph SDK points `base_url` here
and gets live Exact+Semantic caching, complexity model routing, KV prefix tracking,
20-key Groq pool resilience (or OpenRouter via config), and cryptographically verified
savings logged directly into `SavingsLedger`.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
import re
import time
import uuid
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, Header, HTTPException, Response
from pydantic import BaseModel

from awo.billing.savings_ledger import SavingsLedger
from awo.config import AWOSettings
from awo.engine.activity_log import emit_activity
from awo.engine.session_store import record_proxy_session_call
from awo.providers.base import (
    MODEL_PRICING_CATALOG,
    BaseLLMProvider,
    LLMRequest,
    ProviderError,
    create_provider,
    estimate_cost_usd,
    estimate_messages_tokens,
)
from awo.providers.cache import TwoTierSemanticCache

_SIMPLE_PROXY_RE = re.compile(
    r"\b(extract|parse|classify|categorize|json|schema|boolean|format|summarize|tag|validate)\b",
    re.IGNORECASE,
)
_HARD_PROXY_RE = re.compile(
    r"\b(architect|prove|theorem|deep\s+analysis|legal\s+opinion|complex\s+refactor)\b",
    re.IGNORECASE,
)


class ChatCompletionRequest(BaseModel):
    model: str = "openai/gpt-oss-120b"
    messages: List[Dict[str, Any]]
    temperature: float = 0.0
    max_tokens: Optional[int] = None
    tools: Optional[List[Dict[str, Any]]] = None
    response_format: Optional[Dict[str, Any]] = None
    stream: bool = False


def _choose_routed_model(
    requested_model: str,
    messages: List[Dict[str, Any]],
    *,
    provider_name: str,
    policy: str,
    has_tools: bool,
) -> tuple[str, str]:
    """Return `(selected_model, reason)` without altering semantics on complex/hard prompts."""
    if policy == "passthrough" or has_tools:
        return requested_model, "passthrough"

    joined = " ".join(str(m.get("content") or "") for m in messages)
    est_tok = estimate_messages_tokens(messages)
    simple_hits = len(_SIMPLE_PROXY_RE.findall(joined))
    hard_hits = len(_HARD_PROXY_RE.findall(joined))

    is_simple = (hard_hits == 0 and est_tok <= 1800) and (simple_hits > 0 or policy == "aggressive" or est_tok <= 400)
    if not is_simple:
        return requested_model, "keep_requested_complex"

    candidates = sorted(
        [
            m
            for m in MODEL_PRICING_CATALOG.values()
            if m.provider == provider_name and m.reasoning_tier == "light" and m.actively_hosted
        ],
        key=lambda m: m.input_price_per_million_usd + m.output_price_per_million_usd,
    )
    if not candidates:
        return requested_model, "no_light_tier_in_catalog"

    target = candidates[0]
    cur_spec = MODEL_PRICING_CATALOG.get(requested_model)
    cur_rate = (cur_spec.input_price_per_million_usd + cur_spec.output_price_per_million_usd) if cur_spec else 0.50
    tgt_rate = target.input_price_per_million_usd + target.output_price_per_million_usd
    if target.model_id != requested_model and tgt_rate < cur_rate * 0.85:
        return target.model_id, f"complexity_routed:{target.model_id}"
    return requested_model, "already_cost_optimal"


def create_proxy_app(
    *,
    settings: Optional[AWOSettings] = None,
    provider: Optional[BaseLLMProvider] = None,
    cache: Optional[TwoTierSemanticCache] = None,
    ledger: Optional[SavingsLedger] = None,
) -> FastAPI:
    """Construct drop-in OpenAI-compatible AWO optimization proxy FastAPI app."""
    cfg = settings or AWOSettings.from_env()
    db_path = cfg.resolved_db_path()
    eff_cache = cache or (
        TwoTierSemanticCache(
            db_path=db_path,
            ttl_seconds=cfg.cache_ttl_seconds,
            semantic_threshold=cfg.semantic_cache_threshold,
        )
        if cfg.cache_enabled
        else None
    )
    eff_ledger = ledger or SavingsLedger(db_path=db_path)

    @asynccontextmanager
    async def _lifespan(app_inst: FastAPI):
        try:
            yield
        finally:
            if app_inst.state.provider is not None:
                try:
                    await app_inst.state.provider.aclose()
                except Exception:
                    pass
            if app_inst.state.cache is not None:
                try:
                    app_inst.state.cache.close()
                except Exception:
                    pass
            if app_inst.state.ledger is not None:
                try:
                    app_inst.state.ledger.close()
                except Exception:
                    pass

    app = FastAPI(title="AWO Enterprise AI Optimization Proxy", version="2.0.0", lifespan=_lifespan)
    app.state.settings = cfg
    app.state.provider = provider
    app.state.cache = eff_cache
    app.state.ledger = eff_ledger

    def _get_provider() -> BaseLLMProvider:
        if app.state.provider is None:
            app.state.provider = create_provider(cfg)
        return app.state.provider

    @app.get("/health")
    def health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "service": "awo-gateway-proxy",
            "provider_mode": cfg.llm_provider,
            "cache_enabled": eff_cache is not None,
        }

    @app.get("/v1/models")
    def list_models() -> Dict[str, Any]:
        data = [
            {
                "id": m.model_id,
                "object": "model",
                "owned_by": m.provider,
                "context_window": m.context_window,
            }
            for m in MODEL_PRICING_CATALOG.values()
        ]
        return {"object": "list", "data": data}

    @app.get("/v1/awo/stats")
    def gateway_stats() -> Dict[str, Any]:
        return {
            "cache": eff_cache.stats() if eff_cache else {"enabled": False},
            "savings": eff_ledger.tenant_summary(),
            "provider_mode": cfg.llm_provider,
        }

    @app.get("/v1/awo/pool")
    def pool_status() -> Dict[str, Any]:
        try:
            return _get_provider().health_status()
        except Exception as exc:
            return {"status": "unconfigured", "detail": str(exc)}

    @app.get("/v1/awo/savings")
    def savings_summary(tenant_id: Optional[str] = None) -> Dict[str, Any]:
        return eff_ledger.tenant_summary(tenant_id=tenant_id)

    @app.get("/v1/awo/invoice")
    def savings_invoice(tenant_id: str = "default", gain_share_pct: float = 20.0) -> Dict[str, Any]:
        return eff_ledger.generate_gain_share_invoice(tenant_id, gain_share_pct=gain_share_pct)

    @app.post("/v1/chat/completions")
    async def chat_completions(
        payload: ChatCompletionRequest,
        response: Response,
        x_awo_tenant: str = Header(default="default"),
        x_awo_workflow: str = Header(default="proxy_default"),
        x_awo_policy: str = Header(default="balanced"),
    ) -> Dict[str, Any]:
        if payload.stream:
            raise HTTPException(status_code=400, detail="Streaming SSE not enabled in synchronous JSON proxy mode.")

        prov = _get_provider()
        req = LLMRequest(
            messages=payload.messages,
            model=payload.model,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            tools=payload.tools,
            response_format=payload.response_format,
            tenant_id=x_awo_tenant,
        )

        prefix_hit = eff_cache.record_prefix_observation(payload.messages) if eff_cache else False

        # 1. Two-Tier Cache Lookup
        if eff_cache is not None and x_awo_policy != "passthrough":
            cached_resp = eff_cache.lookup(req, payload.model)
            if cached_resp is not None:
                baseline_cost = estimate_cost_usd(
                    payload.model,
                    cached_resp.usage.prompt_tokens,
                    cached_resp.usage.completion_tokens,
                )
                sav_entry = eff_ledger.record_saving(
                    tenant_id=x_awo_tenant,
                    workflow_id=x_awo_workflow,
                    mechanism=f"cache_{cached_resp.cache_tier or 'exact'}",
                    model_requested=payload.model,
                    model_routed=payload.model,
                    tokens_saved=cached_resp.usage.total_tokens,
                    baseline_cost_usd=baseline_cost,
                    optimized_cost_usd=0.0,
                )
                response.headers["X-AWO-Cache"] = f"HIT-{cached_resp.cache_tier or 'exact'}"
                response.headers["X-AWO-Model-Routed"] = payload.model
                response.headers["X-AWO-Saved-USD"] = f"{sav_entry.saved_usd:.8f}"
                emit_activity(db_path=db_path, session_id=x_awo_workflow, source="proxy_api", stage="proxy_cache", status="completed", title=f"Proxy Cache HIT ({payload.model})", detail=f"tenant={x_awo_tenant}", metrics={"saved_usd": round(sav_entry.saved_usd, 6)})
                record_proxy_session_call(db_path=db_path, workflow_id=x_awo_workflow, requested_model=payload.model, routed_model=payload.model, cache_status=f"HIT-{cached_resp.cache_tier or 'exact'}", latency_ms=0.5, prompt_tokens=cached_resp.usage.prompt_tokens, completion_tokens=cached_resp.usage.completion_tokens, baseline_cost_usd=baseline_cost, optimized_cost_usd=0.0, saved_usd=sav_entry.saved_usd, provider=prov.provider_name, response_preview=cached_resp.content)
                return {
                    "id": cached_resp.raw_id or f"chatcmpl-{uuid.uuid4().hex[:10]}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": cached_resp.model,
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": cached_resp.content},
                            "finish_reason": cached_resp.finish_reason,
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                    },
                    "awo_metadata": {
                        "cached": True,
                        "cache_tier": cached_resp.cache_tier,
                        "prefix_hit": prefix_hit,
                        "saved_usd": sav_entry.saved_usd,
                    },
                }

        # 2. Dynamic Complexity Model Routing
        routed_model, route_reason = _choose_routed_model(
            payload.model,
            payload.messages,
            provider_name=prov.provider_name,
            policy=x_awo_policy,
            has_tools=bool(payload.tools),
        )
        req.model = routed_model

        try:
            upstream_resp = await prov.complete(req)
        except ProviderError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

        # 3. Store response keyed by BOTH requested model and routed model cleanly
        if eff_cache is not None and x_awo_policy != "passthrough":
            cache_req = req.model_copy(update={"model": payload.model})
            eff_cache.store(cache_req, payload.model, upstream_resp)

        baseline_cost = estimate_cost_usd(
            payload.model,
            upstream_resp.usage.prompt_tokens,
            upstream_resp.usage.completion_tokens,
        )
        opt_cost = upstream_resp.usage.estimated_cost_usd
        saved_usd = max(0.0, baseline_cost - opt_cost)
        if routed_model != payload.model or saved_usd > 0:
            eff_ledger.record_saving(
                tenant_id=x_awo_tenant,
                workflow_id=x_awo_workflow,
                mechanism="model_routing" if routed_model != payload.model else "prefix_discount",
                model_requested=payload.model,
                model_routed=routed_model,
                tokens_saved=0,
                baseline_cost_usd=baseline_cost,
                optimized_cost_usd=opt_cost,
            )

        response.headers["X-AWO-Cache"] = "MISS"
        response.headers["X-AWO-Model-Routed"] = routed_model
        response.headers["X-AWO-Saved-USD"] = f"{saved_usd:.8f}"
        emit_activity(db_path=db_path, session_id=x_awo_workflow, source="proxy_api", stage="proxy_route", status="completed", title=f"Proxy Route {payload.model} -> {routed_model}", detail=route_reason, metrics={"saved_usd": round(saved_usd, 6)})
        record_proxy_session_call(db_path=db_path, workflow_id=x_awo_workflow, requested_model=payload.model, routed_model=routed_model, cache_status="MISS", latency_ms=upstream_resp.latency_ms, prompt_tokens=upstream_resp.usage.prompt_tokens, completion_tokens=upstream_resp.usage.completion_tokens, baseline_cost_usd=baseline_cost, optimized_cost_usd=opt_cost, saved_usd=saved_usd, provider=prov.provider_name, route_reason=route_reason, response_preview=upstream_resp.content)

        return {
            "id": upstream_resp.raw_id or f"chatcmpl-{uuid.uuid4().hex[:10]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": upstream_resp.model,
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": upstream_resp.content,
                        **({"tool_calls": upstream_resp.tool_calls} if upstream_resp.tool_calls else {}),
                    },
                    "finish_reason": upstream_resp.finish_reason,
                }
            ],
            "usage": {
                "prompt_tokens": upstream_resp.usage.prompt_tokens,
                "completion_tokens": upstream_resp.usage.completion_tokens,
                "total_tokens": upstream_resp.usage.total_tokens,
            },
            "awo_metadata": {
                "cached": False,
                "route_reason": route_reason,
                "routed_model": routed_model,
                "slot_id": upstream_resp.slot_id,
                "prefix_hit": prefix_hit,
                "baseline_cost_usd": baseline_cost,
                "optimized_cost_usd": opt_cost,
                "saved_usd": round(saved_usd, 8),
            },
        }

    return app
