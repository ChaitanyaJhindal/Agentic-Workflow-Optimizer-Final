"""
Google Gemini API Provider (OpenAI-compatible endpoint) with optional OpenRouter JEV fast-pass.
Enables AWO optimizer/judging workloads to run directly on GCP credits while keeping TypeSafe JEV.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Dict, Optional

import httpx

from awo.config import AWOSettings, mask_secret, scrub_secrets
from awo.tracing import record_jev_call, record_llm_call
from awo.providers.base import (
    BaseLLMProvider,
    GeminiConfigError,
    LLMRequest,
    LLMResponse,
    OpenRouterConfigError,
    ProviderError,
    ProviderExhaustedError,
    UsageMetrics,
    estimate_cost_usd,
)
from awo.providers.groq_pool import parse_duration_seconds


class GeminiProvider(BaseLLMProvider):
    """Async Google Gemini provider (OpenAI-compatible endpoint) + optional OpenRouter JEV."""

    provider_name = "gemini"

    def __init__(
        self,
        settings: Optional[AWOSettings] = None,
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        max_retries: int = 4,
    ):
        self.settings = settings or AWOSettings.from_env()
        raw_key = self.settings.gemini_api_key.get_secret_value().strip() if self.settings.gemini_api_key else ""
        if not raw_key or raw_key.startswith("your_"):
            raise GeminiConfigError("GEMINI_API_KEY is missing. Set GEMINI_API_KEY (or GOOGLE_API_KEY) for LLM_PROVIDER=gemini.")
        self._api_key = raw_key
        self.masked_key = mask_secret(raw_key)
        self.max_retries = max(1, int(max_retries))
        self.total_calls = 0
        self.total_errors = 0
        self._transport = transport
        self._client_loop: Optional[asyncio.AbstractEventLoop] = None
        self._client = httpx.AsyncClient(
            base_url=self.settings.gemini_base_url.rstrip("/"),
            timeout=self.settings.request_timeout_seconds,
            transport=transport,
        )

    def _ensure_client(self) -> httpx.AsyncClient:
        """Bind AsyncClient cleanly to the active event loop when no fixed test transport is set."""
        if self._transport is None:
            cur_loop = asyncio.get_running_loop()
            if self._client_loop is not None and (self._client_loop is not cur_loop or self._client_loop.is_closed()):
                self._client = httpx.AsyncClient(
                    base_url=self.settings.gemini_base_url.rstrip("/"),
                    timeout=self.settings.request_timeout_seconds,
                )
            self._client_loop = cur_loop
        return self._client

    def _normalize_model(self, requested: Optional[str]) -> str:
        raw = (requested or self.settings.default_gemini_model or "gemini-2.5-flash").strip()
        return raw[7:] if raw.startswith("google/") else raw

    async def complete(self, request: LLMRequest) -> LLMResponse:
        model_id = self._normalize_model(request.model)
        payload: Dict[str, Any] = {"model": model_id, "messages": list(request.messages), "temperature": request.temperature}
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
        if request.response_format:
            payload["response_format"] = request.response_format

        headers = {"Authorization": f"Bearer {self._api_key}", "Content-Type": "application/json"}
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
                first = (data.get("choices") or [{}])[0]
                msg = first.get("message") or {}
                usage_raw = data.get("usage") or {}
                p_tok = int(usage_raw.get("prompt_tokens") or 0)
                c_tok = int(usage_raw.get("completion_tokens") or 0)
                t_tok = int(usage_raw.get("total_tokens") or (p_tok + c_tok))
                cached_tok = int(((usage_raw.get("prompt_tokens_details") or {}).get("cached_tokens")) or 0)
                reason_tok = int(((usage_raw.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
                used_model = str(data.get("model") or model_id)
                est_cost = estimate_cost_usd(used_model, p_tok, c_tok, cached_tokens=cached_tok)
                last_msg = request.messages[-1] if request.messages else {}
                req_preview = str((last_msg.get("content") if isinstance(last_msg, dict) else "") or "")
                out_preview = str(msg.get("content") or "")
                record_llm_call(
                    provider=self.provider_name, model_id=used_model, caller="gemini.complete",
                    prompt_tokens=p_tok, completion_tokens=c_tok, cached_tokens=cached_tok,
                    cost_usd=est_cost, latency_ms=round(lat_ms, 2), status="ok",
                    prompt_preview=req_preview, output_preview=out_preview,
                )
                return LLMResponse(
                    content=out_preview,
                    model=used_model,
                    provider=self.provider_name,
                    slot_id=f"gemini:{self.masked_key}",
                    finish_reason=str(first.get("finish_reason") or "stop"),
                    tool_calls=list(msg.get("tool_calls") or []),
                    usage=UsageMetrics(
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        cached_tokens=cached_tok,
                        reasoning_tokens=reason_tok,
                        estimated_cost_usd=est_cost,
                    ),
                    latency_ms=round(lat_ms, 2),
                    raw_id=data.get("id"),
                )

            self.total_errors += 1
            last_err = scrub_secrets(resp.text[:300], (self._api_key,))
            if resp.status_code in (400, 401, 403, 404, 422):
                record_llm_call(
                    provider=self.provider_name, model_id=model_id, caller="gemini.complete",
                    latency_ms=round(lat_ms, 2), status="error", error=last_err,
                )
                raise ProviderError(f"Gemini rejected request ({resp.status_code}): {last_err}")

            retry_after = parse_duration_seconds(resp.headers.get("retry-after"))
            await asyncio.sleep(max(retry_after, min(4.0, 0.25 * (2 ** attempt))) + random.uniform(0.0, 0.1))

        record_llm_call(
            provider=self.provider_name, model_id=model_id, caller="gemini.complete",
            status="error", error=last_err,
        )
        raise ProviderExhaustedError(f"GeminiProvider exhausted after {self.max_retries} attempts: {last_err}")

    def health_status(self) -> Dict[str, Any]:
        or_key = self.settings.openrouter_api_key.get_secret_value().strip() if self.settings.openrouter_api_key else ""
        return {
            "provider": self.provider_name,
            "configured": True,
            "masked_key": self.masked_key,
            "base_url": self.settings.gemini_base_url,
            "jev_via_openrouter_configured": bool(or_key and not or_key.startswith("your_")),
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
        """Use Direct TypeSafe credits (`TYPESAFE_API_KEY`) first, falling back to OpenRouter JEV."""
        ts_key = self.settings.typesafe_api_key.get_secret_value().strip() if self.settings.typesafe_api_key else ""
        import time
        from awo.tracing import record_jev_call

        _t0 = time.perf_counter()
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
                        caller="gemini.call_jev",
                        question_count=len(questions or []),
                        latency_ms=(time.perf_counter() - _t0) * 1000.0,
                        answers_summary=data,
                    )
                    return data
            except Exception:
                pass

        or_key = self.settings.openrouter_api_key.get_secret_value().strip() if self.settings.openrouter_api_key else ""
        if not or_key or or_key.startswith("your_"):
            raise OpenRouterConfigError("Neither TYPESAFE_API_KEY nor OPENROUTER_API_KEY configured for JEV fast-pass.")
        payload = {"model": model or self.settings.openrouter_jev_model, "state": state, "questions": questions}
        headers = {
            "Authorization": f"Bearer {or_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": self.settings.openrouter_site_url,
            "X-Title": self.settings.openrouter_app_name,
        }
        resp = await self._ensure_client().post(self.settings.openrouter_jev_url, json=payload, headers=headers, timeout=timeout)
        if not resp.is_success:
            err = scrub_secrets(resp.text[:300], (self._api_key, or_key, ts_key))
            record_jev_call(
                backend="openrouter_jev",
                model_id=str(model or "typesafe/jev-1.14"),
                caller="gemini.call_jev",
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
            caller="gemini.call_jev",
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
