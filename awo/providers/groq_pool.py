"""
Header-Aware Token-Bucket + Least-Loaded Health Pool Scheduler for Groq API Keys.

Eliminates single-key 429 rate limits by maintaining per-slot remaining RPM/TPM headroom
from Groq's `x-ratelimit-*` response headers, reserving estimated tokens atomically
under `asyncio.Lock()`, and failing over immediately across all configured key slots.
"""

from __future__ import annotations

import asyncio
import random
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import httpx

from awo.config import AWOSettings, mask_secret, scrub_secrets
from awo.tracing import record_llm_call
from awo.providers.base import (
    BaseLLMProvider,
    LLMRequest,
    LLMResponse,
    ProviderError,
    ProviderExhaustedError,
    UsageMetrics,
    estimate_cost_usd,
    estimate_messages_tokens,
)
from awo.providers.groq_slots import GroqKeySlot, parse_duration_seconds

__all__ = ["GroqKeySlot", "GroqPoolProvider", "parse_duration_seconds"]


class GroqPoolProvider(BaseLLMProvider):
    """Async multi-key Groq provider using header-aware headroom scheduling and instant failover."""

    provider_name = "groq"

    def __init__(
        self,
        settings: Optional[AWOSettings] = None,
        *,
        transport: Optional[httpx.AsyncBaseTransport] = None,
        clock: Optional[Callable[[], float]] = None,
        event_hook: Optional[Callable[[str, Dict[str, Any]], None]] = None,
    ):
        self.settings = settings or AWOSettings.from_env()
        entries = self.settings.groq_key_entries()
        if not entries:
            raise ProviderError(
                "GroqPoolProvider initialized with 0 API keys. Configure GROQ_API_KEY(_1..N)."
            )
        self._slots: List[GroqKeySlot] = [
            GroqKeySlot(
                slot_id=f"groq_slot_{idx + 1:02d}",
                env_name=env_name,
                masked_key=mask_secret(secret),
                _secret_key=secret,
            )
            for idx, (env_name, secret) in enumerate(entries)
        ]
        self._secrets: Tuple[str, ...] = tuple(s._secret_key for s in self._slots)
        self._lock = asyncio.Lock()
        self._clock = clock or time.monotonic
        self._event_hook = event_hook
        self._rr_cursor = 0
        self._total_requests = 0
        self._total_failovers = 0

        self._client = httpx.AsyncClient(
            base_url=self.settings.groq_base_url.rstrip("/"),
            timeout=self.settings.request_timeout_seconds,
            transport=transport,
            limits=httpx.Limits(max_connections=100, max_keepalive_connections=40),
        )

    def _emit(self, event_type: str, payload: Dict[str, Any]) -> None:
        if self._event_hook is not None:
            try:
                self._event_hook(event_type, payload)
            except Exception:
                pass

    async def _reserve_slot(self, est_tokens: int) -> Tuple[Optional[GroqKeySlot], float]:
        """Select highest-score healthy slot under lock, or return `(None, wait_seconds)`."""
        async with self._lock:
            now = self._clock()
            healthy = [s for s in self._slots if s.is_healthy(now)]
            if not healthy:
                ready_times = [s.earliest_ready_at() for s in self._slots if not s.auth_failed]
                if not ready_times:
                    return None, -1.0
                wait_s = max(0.05, min(ready_times) - now)
                return None, min(wait_s, 5.0)

            # Break ties cleanly across slots so load distributes evenly even on cold start
            n = len(healthy)
            rotated = [healthy[(self._rr_cursor + i) % n] for i in range(n)]
            self._rr_cursor = (self._rr_cursor + 1) % max(1, len(self._slots))

            best = max(rotated, key=lambda s: s.score(est_tokens, now))
            best.in_flight += 1
            best.reserved_tokens += est_tokens
            return best, 0.0

    async def _release_slot(
        self,
        slot: GroqKeySlot,
        est_tokens: int,
        *,
        headers: Optional[httpx.Headers] = None,
        status_code: int = 200,
        latency_ms: float = 0.0,
        error_text: str = "",
    ) -> None:
        async with self._lock:
            now = self._clock()
            slot.in_flight = max(0, slot.in_flight - 1)
            slot.reserved_tokens = max(0, slot.reserved_tokens - est_tokens)
            slot.total_calls += 1

            if latency_ms > 0:
                slot.ewma_latency_ms = 0.7 * slot.ewma_latency_ms + 0.3 * latency_ms

            if headers:
                lim_req = headers.get("x-ratelimit-limit-requests")
                rem_req = headers.get("x-ratelimit-remaining-requests")
                rst_req = headers.get("x-ratelimit-reset-requests")
                lim_tok = headers.get("x-ratelimit-limit-tokens")
                rem_tok = headers.get("x-ratelimit-remaining-tokens")
                rst_tok = headers.get("x-ratelimit-reset-tokens")

                if lim_req and lim_req.isdigit():
                    slot.limit_requests = max(1, int(lim_req))
                if rem_req and rem_req.lstrip("-").isdigit():
                    slot.remaining_requests = max(0, int(rem_req))
                if rst_req:
                    sec = parse_duration_seconds(rst_req)
                    if sec > 0:
                        slot.reset_requests_at = now + sec

                if lim_tok and lim_tok.isdigit():
                    slot.limit_tokens = max(1, int(lim_tok))
                if rem_tok and rem_tok.lstrip("-").isdigit():
                    slot.remaining_tokens = max(0, int(rem_tok))
                if rst_tok:
                    sec = parse_duration_seconds(rst_tok)
                    if sec > 0:
                        slot.reset_tokens_at = now + sec

            if status_code == 429:
                slot.total_429s += 1
                retry_after = parse_duration_seconds(headers.get("retry-after") if headers else None)
                reset_wait = max(
                    max(0.0, slot.reset_requests_at - now),
                    max(0.0, slot.reset_tokens_at - now),
                )
                low_err = error_text.lower()
                if "tokens per day" in low_err or "tpd" in low_err or "daily" in low_err:
                    slot.tpd_exhausted_until = now + max(300.0, retry_after)
                    reason = "tpd_exhausted"
                else:
                    slot.cooldown_until = now + max(0.25, retry_after, reset_wait)
                    reason = "rpm_or_tpm_429"
                self._emit(
                    "provider_failover",
                    {"slot_id": slot.slot_id, "status_code": 429, "reason": reason},
                )
            elif status_code in (401, 403):
                slot.total_errors += 1
                slot.auth_failed = True
                self._emit(
                    "provider_failover",
                    {"slot_id": slot.slot_id, "status_code": status_code, "reason": "auth_invalid"},
                )
            elif status_code >= 500 or status_code == 0:
                slot.total_errors += 1
                slot.cooldown_until = now + 1.5
                self._emit(
                    "provider_failover",
                    {"slot_id": slot.slot_id, "status_code": status_code, "reason": "transient_error"},
                )

    async def complete(self, request: LLMRequest) -> LLMResponse:
        model_id = request.model or self.settings.default_groq_model
        est_tokens = estimate_messages_tokens(request.messages) + (request.max_tokens or 256)
        payload: Dict[str, Any] = {
            "model": model_id,
            "messages": request.messages,
            "temperature": request.temperature,
        }
        if request.max_tokens is not None:
            payload["max_tokens"] = request.max_tokens
        if request.tools:
            payload["tools"] = request.tools
        if request.response_format:
            payload["response_format"] = request.response_format
        if request.extra_body:
            payload.update(request.extra_body)

        max_attempts = max(len(self._slots) + 2, self.settings.groq_max_retries)
        errors: List[str] = []
        self._total_requests += 1

        for attempt in range(max_attempts):
            slot, wait_s = await self._reserve_slot(est_tokens)
            if slot is None:
                if wait_s < 0:
                    record_llm_call(
                        provider=self.provider_name, model_id=model_id, caller="groq.complete",
                        status="error", error="All Groq API keys failed authentication.",
                    )
                    raise ProviderExhaustedError("All Groq API keys failed authentication.")
                await asyncio.sleep(wait_s + random.uniform(0.01, 0.08))
                continue

            if attempt > 0:
                self._total_failovers += 1

            t0 = self._clock()
            try:
                resp = await self._client.post(
                    "/chat/completions",
                    json=payload,
                    headers={"Authorization": f"Bearer {slot._secret_key}"},
                    timeout=request.timeout_seconds or self.settings.request_timeout_seconds,
                )
            except httpx.HTTPError as exc:
                lat_ms = (self._clock() - t0) * 1000.0
                err_msg = scrub_secrets(str(exc), self._secrets)
                errors.append(f"{slot.slot_id}:transport:{err_msg}")
                await self._release_slot(slot, est_tokens, status_code=0, latency_ms=lat_ms, error_text=err_msg)
                continue

            lat_ms = (self._clock() - t0) * 1000.0
            if resp.status_code == 200:
                data = resp.json()
                await self._release_slot(
                    slot,
                    est_tokens,
                    headers=resp.headers,
                    status_code=200,
                    latency_ms=lat_ms,
                )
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
                cost = estimate_cost_usd(model_id, p_tok, c_tok, cached_tokens=cached_tok)
                last_msg = request.messages[-1] if request.messages else {}
                req_preview = str((last_msg.get("content") if isinstance(last_msg, dict) else "") or "")
                out_preview = str(msg.get("content") or "")
                record_llm_call(
                    provider=self.provider_name, model_id=str(data.get("model") or model_id), caller="groq.complete",
                    prompt_tokens=p_tok, completion_tokens=c_tok, cached_tokens=cached_tok,
                    cost_usd=cost, latency_ms=round(lat_ms, 2), status="ok",
                    prompt_preview=req_preview, output_preview=out_preview,
                )
                return LLMResponse(
                    content=str(msg.get("content") or ""),
                    model=str(data.get("model") or model_id),
                    provider=self.provider_name,
                    slot_id=slot.slot_id,
                    finish_reason=str(first.get("finish_reason") or "stop"),
                    tool_calls=list(msg.get("tool_calls") or []),
                    usage=UsageMetrics(
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        cached_tokens=cached_tok,
                        estimated_cost_usd=cost,
                    ),
                    latency_ms=round(lat_ms, 2),
                    raw_id=data.get("id"),
                )

            err_body = scrub_secrets(resp.text[:300], self._secrets)
            await self._release_slot(
                slot,
                est_tokens,
                headers=resp.headers,
                status_code=resp.status_code,
                latency_ms=lat_ms,
                error_text=err_body,
            )
            errors.append(f"{slot.slot_id}:http_{resp.status_code}:{err_body}")
            # Non-retryable 400-level client bugs fail fast without burning every slot
            if resp.status_code in (400, 404, 422):
                record_llm_call(
                    provider=self.provider_name, model_id=model_id, caller="groq.complete",
                    latency_ms=round(lat_ms, 2), status="error", error=err_body,
                )
                raise ProviderError(f"Groq rejected request ({resp.status_code}): {err_body}")

        record_llm_call(
            provider=self.provider_name, model_id=model_id, caller="groq.complete",
            status="error", error="; ".join(errors[-4:]),
        )
        raise ProviderExhaustedError(
            f"GroqPoolProvider exhausted after {max_attempts} attempts: {'; '.join(errors[-4:])}"
        )

    def pool_health(self) -> Dict[str, Any]:
        """Return safe, masked telemetry across all configured Groq slots."""
        now = self._clock()
        snaps = [s.public_snapshot(now) for s in self._slots]
        return {
            "provider": self.provider_name,
            "total_slots": len(snaps),
            "healthy_slots": sum(1 for s in snaps if s["state"] == "healthy"),
            "cooling_slots": sum(1 for s in snaps if s["state"] == "cooling_down"),
            "tpd_exhausted_slots": sum(1 for s in snaps if s["state"] == "tpd_exhausted"),
            "auth_failed_slots": sum(1 for s in snaps if s["state"] == "auth_failed"),
            "total_requests": self._total_requests,
            "total_failovers": self._total_failovers,
            "slots": snaps,
        }

    def health_status(self) -> Dict[str, Any]:
        return self.pool_health()

    async def aclose(self) -> None:
        await self._client.aclose()
