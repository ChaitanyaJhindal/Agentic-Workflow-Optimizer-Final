"""
Production OpenRouter API Provider (Config-Driven Switch).
Activates whenever `LLM_PROVIDER=openrouter` (with `OPENROUTER_API_KEY`).
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Dict, Optional

import httpx

import time
from awo.config import AWOSettings, mask_secret, scrub_secrets
from awo.tracing import record_jev_call, record_llm_call
from awo.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    OpenRouterConfigError,
    ProviderError,
    ProviderExhaustedError,
    UsageMetrics,
    estimate_cost_usd,
)
from awo.providers.groq_pool import parse_duration_seconds


def apply_openrouter_routing_suffix(model_id: str, suffix: str = "") -> str:
    """Safely append `:nitro` (speed) or `:floor` (price) suffix when not already present."""
    clean = str(model_id or "").strip()
    if not suffix or not clean or clean.endswith((":nitro", ":floor", ":free", ":online")):
        return clean
    if suffix in (":nitro", ":floor"):
        return f"{clean}{suffix}"
    return clean


class OpenRouterProvider(BaseLLMProvider):
    """Async OpenRouter provider supporting model routing prefs, native fallback arrays, prompt caching, and cost accounting."""

    provider_name = "openrouter"

    def __init__(
        self,
        settings: Optional[AWOSettings] = None,
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        provider_prefs: Optional[Dict[str, Any]] = None,
        max_retries: int = 4,
    ):
        self.settings = settings or AWOSettings.from_env()
        raw_key = (
            self.settings.openrouter_api_key.get_secret_value().strip()
            if self.settings.openrouter_api_key
            else ""
        )
        if not raw_key or raw_key.startswith("your_"):
            raise OpenRouterConfigError(
                "OPENROUTER_API_KEY is missing. Set LLM_PROVIDER=groq to use the Groq pool or configure OPENROUTER_API_KEY."
            )
        self._api_key = raw_key
        self.masked_key = mask_secret(raw_key)
        self.provider_prefs = dict(provider_prefs) if provider_prefs is not None else {"sort": "throughput"}
        self.max_retries = max(1, int(max_retries))
        self.total_calls = 0
        self.total_errors = 0

        self._transport = transport
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._client = httpx.AsyncClient(
            base_url=self.settings.openrouter_base_url.rstrip("/"),
            timeout=self.settings.request_timeout_seconds,
            transport=transport,
        )

    def _ensure_client(self) -> httpx.AsyncClient:
        """Bind AsyncClient safely to the active running event loop when no custom transport is fixed."""
        if self._transport is None:
            cur_loop = asyncio.get_running_loop()
            if self._client_loop is not None and (self._client_loop is not cur_loop or self._client_loop.is_closed()):
                self._client = httpx.AsyncClient(
                    base_url=self.settings.openrouter_base_url.rstrip("/"),
                    timeout=self.settings.request_timeout_seconds,
                )
            self._client_loop = cur_loop
        return self._client

    async def complete(self, request: LLMRequest) -> LLMResponse:
        model_id = request.model or self.settings.default_openrouter_model
        msgs = list(request.messages)
        if request.cache_control and msgs and msgs[0].get("role") == "system" and isinstance(msgs[0].get("content"), str):
            msgs[0] = {
                "role": "system",
                "content": [{"type": "text", "text": msgs[0]["content"], "cache_control": request.cache_control}],
            }
        extra = dict(request.extra_body or {})
        routing_suffix = str(extra.pop("awo_routing_suffix", "") or "")
        model_id = apply_openrouter_routing_suffix(model_id, routing_suffix)
        req_prov_prefs = extra.pop("provider", None)
        merged_prov = dict(self.provider_prefs)
        if isinstance(req_prov_prefs, dict):
            merged_prov.update(req_prov_prefs)
        if extra.pop("zdr", False) or merged_prov.get("zdr"):
            merged_prov["zdr"] = True
            merged_prov.setdefault("data_collection", "deny")

        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": msgs,
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
        if request.response_format:
            payload["response_format"] = request.response_format
        if merged_prov:
            payload["provider"] = merged_prov
        fallback_models = extra.pop("models", None)
        if isinstance(fallback_models, list) and len(fallback_models) >= 1:
            payload["models"] = [apply_openrouter_routing_suffix(str(m), routing_suffix) for m in fallback_models[:4]]
        if extra:
            payload.update(extra)

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "HTTP-Referer": self.settings.openrouter_site_url,
            "X-Title": self.settings.openrouter_app_name,
        }

        client = self._ensure_client()
        last_err = ""
        for attempt in range(self.max_retries):
            self.total_calls += 1
            t0 = time.monotonic()
            try:
                resp = await client.post(
                    "/chat/completions",
                    json=payload,
                    headers=headers,
                    timeout=request.timeout_seconds or self.settings.request_timeout_seconds,
                )
            except httpx.HTTPError as exc:
                self.total_errors += 1
                last_err = scrub_secrets(str(exc), (self._api_key,))
                await asyncio.sleep(min(2.0, 0.2 * (2 ** attempt) + random.uniform(0.0, 0.1)))
                continue

            lat_ms = (time.monotonic() - t0) * 1000.0
            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                first = choices[0] if choices else {}
                msg = first.get("message") or {}
                usage_raw = data.get("usage") or {}
                p_tok = int(usage_raw.get("prompt_tokens") or 0)
                c_tok = int(usage_raw.get("completion_tokens") or 0)
                t_tok = int(usage_raw.get("total_tokens") or (p_tok + c_tok))
                cached_tok = int(
                    ((usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0
                )
                reason_tok = int(
                    ((usage_raw.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0
                )
                reported_cost = usage_raw.get("cost")
                est_cost = (
                    float(reported_cost)
                    if reported_cost is not None
                    else estimate_cost_usd(model_id, p_tok, c_tok, cached_tokens=cached_tok)
                )
                req_preview = str((msgs[-1].get("content") if msgs and isinstance(msgs[-1], dict) else "") or "")
                out_preview = str(msg.get("content") or "")
                used_m = str(data.get("model") or model_id)
                record_llm_call(
                    provider=self.provider_name, model_id=used_m, caller="openrouter.complete",
                    prompt_tokens=p_tok, completion_tokens=c_tok, cached_tokens=cached_tok,
                    cost_usd=est_cost, latency_ms=round(lat_ms, 2), status="ok",
                    prompt_preview=req_preview, output_preview=out_preview,
                )
                return LLMResponse(
                    content=str(msg.get("content") or ""),
                    model=str(data.get("model") or model_id),
                    provider=self.provider_name,
                    slot_id=f"openrouter:{self.masked_key}",
                    finish_reason=str(first.get("finish_reason") or "stop"),
                    tool_calls=list(msg.get("tool_calls") or []),
                    usage=UsageMetrics(
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        cached_tokens=cached_tok,
                        reasoning_tokens=reason_tok,
                        estimated_cost_usd=est_cost,
                        provider_reported_cost_usd=float(reported_cost) if reported_cost is not None else None,
                    ),
                    latency_ms=round(lat_ms, 2),
                    raw_id=data.get("id"),
                )

            self.total_errors += 1
            last_err = scrub_secrets(resp.text[:300], (self._api_key,))
            if resp.status_code in (400, 401, 402, 403, 404, 422):
                record_llm_call(
                    provider=self.provider_name, model_id=model_id, caller="openrouter.complete",
                    latency_ms=round(lat_ms, 2), status="error", error=last_err,
                )
                raise ProviderError(f"OpenRouter rejected request ({resp.status_code}): {last_err}")

            retry_after = parse_duration_seconds(resp.headers.get("retry-after"))
            wait_s = max(retry_after, min(4.0, 0.25 * (2 ** attempt))) + random.uniform(0.0, 0.1)
            await asyncio.sleep(wait_s)

        record_llm_call(
            provider=self.provider_name, model_id=model_id, caller="openrouter.complete",
            status="error", error=last_err,
        )
        raise ProviderExhaustedError(
            f"OpenRouterProvider exhausted after {self.max_retries} attempts: {last_err}"
        )

    def health_status(self) -> Dict[str, Any]:
        return {
            "provider": self.provider_name,
            "configured": True,
            "masked_key": self.masked_key,
            "base_url": self.settings.openrouter_base_url,
            "total_calls": self.total_calls,
            "total_errors": self.total_errors,
        }

    async def call_jev(
        self,
        state: Dict[str, Any],
        questions: Dict[str, Any],
        *,
        model: Optional[str] = None,
        timeout: float = 15.0,
    ) -> Dict[str, Any]:
        """Call TypeSafe JEV directly using TypeSafe credits first, falling back to OpenRouter JEV."""
        _t0 = time.perf_counter()
        ts_key = self.settings.typesafe_api_key.get_secret_value().strip() if self.settings.typesafe_api_key else ""
        if self.settings.typesafe_enabled and ts_key and not ts_key.startswith("your_"):
            ts_payload = {"model": model or self.settings.typesafe_model, "state": state, "questions": questions}
            ts_headers = {"Authorization": f"Bearer {ts_key}", "Content-Type": "application/json"}
            try:
                ts_resp = await self._ensure_client().post(self.settings.typesafe_base_url, json=ts_payload, headers=ts_headers, timeout=timeout)
                if ts_resp.is_success:
                    data = ts_resp.json()
                    record_jev_call(
                        backend="typesafe_direct",
                        model_id=str(model or self.settings.typesafe_model),
                        caller="openrouter.call_jev",
                        question_count=len(questions or []),
                        latency_ms=(time.perf_counter() - _t0) * 1000.0,
                        answers_summary=data,
                    )
                    return data
            except Exception:
                pass

        target_url = self.settings.openrouter_jev_url
        payload = {
            "model": model or self.settings.openrouter_jev_model,
            "state": state,
            "questions": questions,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.settings.openrouter_site_url,
            "X-Title": self.settings.openrouter_app_name,
        }
        resp = await self._ensure_client().post(target_url, json=payload, headers=headers, timeout=timeout)
        if not resp.is_success:
            err = scrub_secrets(resp.text[:300], (self._api_key, ts_key))
            record_jev_call(
                backend="openrouter_jev",
                model_id=str(model or "typesafe/jev-1.14"),
                caller="openrouter.call_jev",
                question_count=len(questions or []),
                latency_ms=(time.perf_counter() - _t0) * 1000.0,
                status="error",
                error=err,
            )
            raise ProviderError(f"OpenRouter JEV failed ({resp.status_code}): {err}")
        data = resp.json()
        record_jev_call(
            backend="openrouter_jev",
            model_id=str(model or "typesafe/jev-1.14"),
            caller="openrouter.call_jev",
            question_count=len(questions or []),
            latency_ms=(time.perf_counter() - _t0) * 1000.0,
            answers_summary=data,
        )
        return data

    async def aclose(self) -> None:
        try:
            await self._client.aclose()
        except RuntimeError:
            pass
