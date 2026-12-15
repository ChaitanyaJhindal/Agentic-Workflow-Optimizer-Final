"""
Async Shadow Replay Runner:
Replays historical prompts/inputs concurrently against `BaseLLMProvider` with proposed
model routing, prompt compression, or caching overrides to capture empirical outputs
before rolling changes to production.
"""

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from awo.providers.base import BaseLLMProvider, LLMRequest
from awo.providers.cache import TwoTierSemanticCache


class ShadowSamplePair(BaseModel):
    sample_id: str
    node_id: str
    cluster_id: Optional[str] = None
    baseline_output: Any
    optimized_output: Any
    baseline_latency_ms: float = 0.0
    optimized_latency_ms: float = 0.0
    baseline_tokens: int = 0
    optimized_tokens: int = 0
    baseline_cost_usd: float = 0.0
    optimized_cost_usd: float = 0.0
    cached: bool = False
    error: Optional[str] = None


class ShadowReplayResult(BaseModel):
    workflow_id: str
    sample_pairs: List[ShadowSamplePair] = Field(default_factory=list)
    total_replayed: int = 0
    errors: List[str] = Field(default_factory=list)


class ShadowReplayRunner:
    """Runs shadow inference batches concurrently through `BaseLLMProvider`."""

    def __init__(
        self,
        provider: BaseLLMProvider,
        *,
        cache: Optional[TwoTierSemanticCache] = None,
        max_concurrency: int = 8,
    ):
        self.provider = provider
        self.cache = cache
        self.max_concurrency = max(1, int(max_concurrency))

    async def replay_samples(
        self,
        workflow_id: str,
        samples: List[Dict[str, Any]],
        *,
        model_override: Optional[str] = None,
        system_prompt_override: Optional[str] = None,
        use_cache: bool = True,
    ) -> ShadowReplayResult:
        sem = asyncio.Semaphore(self.max_concurrency)

        async def _run_one(idx: int, item: Dict[str, Any]) -> ShadowSamplePair:
            sid = str(item.get("sample_id") or f"s_{idx}")
            nid = str(item.get("node_id") or "node")
            cid_raw = item.get("cluster_id") or item.get("session_id") or item.get("trace_id")
            cid = str(cid_raw) if cid_raw else None
            raw_msgs = list(item.get("messages") or [])
            if not raw_msgs:
                sys_p = system_prompt_override or str(item.get("system_prompt") or "")
                usr_p = str(item.get("prompt") or item.get("input") or "")
                if sys_p:
                    raw_msgs.append({"role": "system", "content": sys_p})
                raw_msgs.append({"role": "user", "content": usr_p})
            elif system_prompt_override is not None:
                raw_msgs = [
                    ({"role": "system", "content": system_prompt_override} if m.get("role") == "system" else m)
                    for m in raw_msgs
                ]

            target_model = model_override or item.get("optimized_model") or item.get("model")
            req = LLMRequest(
                messages=raw_msgs,
                model=target_model,
                temperature=float(item.get("temperature", 0.0)),
                max_tokens=item.get("max_tokens"),
            )

            async with sem:
                if use_cache and self.cache is not None:
                    cached_resp = self.cache.lookup(req, target_model or "")
                    if cached_resp is not None:
                        return ShadowSamplePair(
                            sample_id=sid,
                            node_id=nid,
                            cluster_id=cid,
                            baseline_output=item.get("baseline_output"),
                            optimized_output=cached_resp.content,
                            baseline_latency_ms=float(item.get("baseline_latency_ms") or 0.0),
                            optimized_latency_ms=1.0,
                            baseline_tokens=int(item.get("baseline_tokens") or 0),
                            optimized_tokens=0,
                            baseline_cost_usd=float(item.get("baseline_cost_usd") or 0.0),
                            optimized_cost_usd=0.0,
                            cached=True,
                        )
                try:
                    resp = await self.provider.complete(req)
                    if use_cache and self.cache is not None:
                        self.cache.store(req, resp.model, resp)
                    return ShadowSamplePair(
                        sample_id=sid,
                        node_id=nid,
                        cluster_id=cid,
                        baseline_output=item.get("baseline_output"),
                        optimized_output=resp.content,
                        baseline_latency_ms=float(item.get("baseline_latency_ms") or 0.0),
                        optimized_latency_ms=resp.latency_ms,
                        baseline_tokens=int(item.get("baseline_tokens") or 0),
                        optimized_tokens=resp.usage.total_tokens,
                        baseline_cost_usd=float(item.get("baseline_cost_usd") or 0.0),
                        optimized_cost_usd=resp.usage.estimated_cost_usd,
                        cached=False,
                    )
                except Exception as exc:
                    return ShadowSamplePair(
                        sample_id=sid,
                        node_id=nid,
                        cluster_id=cid,
                        baseline_output=item.get("baseline_output"),
                        optimized_output=None,
                        baseline_latency_ms=float(item.get("baseline_latency_ms") or 0.0),
                        baseline_tokens=int(item.get("baseline_tokens") or 0),
                        baseline_cost_usd=float(item.get("baseline_cost_usd") or 0.0),
                        error=str(exc),
                    )

        pairs = await asyncio.gather(*(_run_one(i, s) for i, s in enumerate(samples)))
        errs = [p.error for p in pairs if p.error]
        return ShadowReplayResult(
            workflow_id=workflow_id,
            sample_pairs=list(pairs),
            total_replayed=len(pairs),
            errors=errs,
        )
