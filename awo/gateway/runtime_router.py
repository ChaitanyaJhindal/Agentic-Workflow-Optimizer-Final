"""
Runtime Proxy Router & 1-Hop Cascade Escalator (`<= 350L`):
Extracted cleanly from `awo/gateway/proxy.py` (keeping `proxy.py <= 315L`):
  1. Sub-5ms SQLite pin lookup (`ModelRoutingLedger`) by `(workflow_id, node_id)`.
  2. Tool-safe & JSON-schema-safe unpinned pre-router over live cached `CatalogSnapshot`.
  3. FrugalGPT / Cascade-Routing 1-hop escalation on empty/invalid JSON/malformed tool calls.
  4. OpenRouter native `models: [primary, *fallback_chain]` failover & `:nitro`/`:floor`/ZDR prefs.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from awo.config import AWOSettings
from awo.optimizers.routing_ledger import ModelRoutingLedger
from awo.optimizers.routing_models import CatalogModelSpec, CatalogSnapshot
from awo.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, estimate_messages_tokens
from awo.providers.openrouter_catalog import OpenRouterCatalogClient

_SIMPLE_PROXY_RE = re.compile(
    r"\b(extract|parse|classify|categorize|json|schema|boolean|format|summarize|tag|validate)\b",
    re.IGNORECASE,
)
_HARD_PROXY_RE = re.compile(
    r"\b(architect|prove|theorem|deep\s+analysis|legal\s+opinion|complex\s+refactor)\b",
    re.IGNORECASE,
)


@dataclass
class RuntimeRouteResolution:
    selected_model: str
    reason: str
    escalate_model: Optional[str] = None
    fallback_chain: List[str] = field(default_factory=list)
    openrouter_suffix: str = ""
    require_zdr: bool = False
    is_pinned: bool = False


def choose_routed_model(
    requested_model: str,
    messages: List[Dict[str, Any]],
    *,
    provider_name: str,
    policy: str,
    has_tools: bool,
    has_structured_output: bool = False,
    catalog_snapshot: Optional[CatalogSnapshot] = None,
) -> Tuple[str, str]:
    """Deterministic pre-router over cached `CatalogSnapshot` honoring tool & schema capabilities."""
    if policy == "passthrough":
        return requested_model, "passthrough"

    joined = " ".join(str(m.get("content") or "") for m in messages)
    est_tok = estimate_messages_tokens(messages)
    simple_hits = len(_SIMPLE_PROXY_RE.findall(joined))
    hard_hits = len(_HARD_PROXY_RE.findall(joined))
    is_simple = (hard_hits == 0 and est_tok <= 1800) and (simple_hits > 0 or policy == "aggressive" or est_tok <= 400)
    if not is_simple:
        return requested_model, "keep_requested_complex"

    snap = catalog_snapshot
    if snap is None:
        cli = OpenRouterCatalogClient(Path(":memory:"))
        try:
            snap = cli.get_snapshot(provider=provider_name, allow_live_fetch=False, allow_legacy_fallback=True)
        finally:
            cli.close()

    eligible: List[CatalogModelSpec] = []
    for m in snap.models:
        if m.prompt_price_per_token_usd < 0.0 or m.endpoint_status == "down":
            continue
        if m.context_length < max(1024, est_tok * 2):
            continue
        params = set(m.supported_parameters)
        if has_tools and params and "tools" not in params:
            continue
        if has_structured_output and params and not ({"structured_outputs", "response_format"} & params):
            continue
        if m.legacy_tier in ("heavy",):
            continue
        eligible.append(m)

    if not eligible:
        return requested_model, "no_eligible_budget_model_in_catalog"

    def _rate(m: CatalogModelSpec) -> float:
        return (m.prompt_price_per_token_usd * 0.7 + m.completion_price_per_token_usd * 0.3) * 1_000_000.0

    eligible.sort(key=lambda m: (_rate(m), m.p50_latency_ms_q or 999900, m.canonical_slug))
    target = eligible[0]
    cur_spec = next((m for m in snap.models if m.model_id == requested_model or m.canonical_slug == requested_model), None)
    cur_rate = _rate(cur_spec) if cur_spec is not None else 0.50
    if target.model_id != requested_model and _rate(target) < cur_rate * 0.85:
        return target.model_id, f"catalog_routed:{target.model_id}"
    return requested_model, "already_cost_optimal"


def _response_needs_escalation(
    resp: LLMResponse,
    *,
    has_tools: bool,
    has_structured_output: bool,
) -> Optional[str]:
    """Detect deterministic failure signals justifying 1-hop Cascade Routing escalation."""
    txt = (resp.content or "").strip()
    if not txt and not resp.tool_calls:
        return "empty_output"
    if has_structured_output and txt:
        if not (txt.startswith("{") or txt.startswith("[")):
            return "schema_parse_error"
        try:
            json.loads(txt)
        except Exception:
            return "schema_parse_error"
    if has_tools and resp.tool_calls:
        for tc in resp.tool_calls:
            fn = tc.get("function") if isinstance(tc, dict) else None
            args_raw = (fn or {}).get("arguments") if isinstance(fn, dict) else None
            if isinstance(args_raw, str) and args_raw.strip():
                try:
                    json.loads(args_raw)
                except Exception:
                    return "tool_call_invalid"
    return None


class RuntimeModelRouter:
    """Sub-5ms SQLite pin lookup + live catalog router + 1-hop Cascade Escalator."""

    def __init__(self, db_path: Path, settings: AWOSettings) -> None:
        self.db_path = Path(db_path)
        self.settings = settings
        self._ledger = ModelRoutingLedger(self.db_path)
        self._catalog = OpenRouterCatalogClient(self.db_path, settings=settings)

    def list_catalog_dicts(self, *, fallback_catalog: Dict[str, Any]) -> List[Dict[str, Any]]:
        snap = self._catalog.get_snapshot(
            provider="openrouter" if self.settings.llm_provider == "openrouter" else self.settings.llm_provider,
            ttl_seconds=self.settings.routing_catalog_ttl_seconds,
            allow_live_fetch=False,
            allow_legacy_fallback=True,
        )
        if snap.models:
            return [
                {
                    "id": m.model_id,
                    "canonical_slug": m.canonical_slug,
                    "object": "model",
                    "owned_by": m.provider,
                    "context_window": m.context_length,
                    "zdr_supported": m.zdr_supported,
                }
                for m in snap.models
            ]
        return [
            {"id": m.model_id, "object": "model", "owned_by": m.provider, "context_window": m.context_window}
            for m in fallback_catalog.values()
        ]

    def resolve(
        self,
        *,
        workflow_id: str,
        node_id: Optional[str],
        requested_model: str,
        messages: List[Dict[str, Any]],
        provider_name: str,
        policy: str,
        has_tools: bool,
        has_structured_output: bool,
        require_zdr: bool = False,
    ) -> RuntimeRouteResolution:
        if policy == "passthrough":
            return RuntimeRouteResolution(selected_model=requested_model, reason="passthrough")

        if node_id:
            pin = self._ledger.get_latest_pin_for_node(node_id, workflow_hash=workflow_id)
            if pin is not None:
                esc = pin.cascade_policy.escalate_model_id if (pin.cascade_policy and pin.cascade_policy.enabled) else None
                return RuntimeRouteResolution(
                    selected_model=pin.pinned_model_id,
                    reason=f"pinned:{pin.pin_action}",
                    escalate_model=esc,
                    fallback_chain=list(pin.fallback_slugs),
                    require_zdr=require_zdr,
                    is_pinned=True,
                )

        snap = self._catalog.get_snapshot(
            provider=provider_name,
            ttl_seconds=self.settings.routing_catalog_ttl_seconds,
            allow_live_fetch=False,
            allow_legacy_fallback=True,
        )
        routed, reason = choose_routed_model(
            requested_model,
            messages,
            provider_name=provider_name,
            policy=policy,
            has_tools=has_tools,
            has_structured_output=has_structured_output,
            catalog_snapshot=snap,
        )
        esc_model = requested_model if (routed != requested_model and policy != "aggressive") else None
        fb_chain = [m.model_id for m in snap.models if m.model_id != routed and m.endpoint_status != "down"][:2]
        return RuntimeRouteResolution(
            selected_model=routed,
            reason=reason,
            escalate_model=esc_model,
            fallback_chain=fb_chain,
            openrouter_suffix=":nitro" if policy == "latency" else "",
            require_zdr=require_zdr,
        )

    async def complete_with_cascade(
        self,
        prov: BaseLLMProvider,
        req: LLMRequest,
        route: RuntimeRouteResolution,
        *,
        has_tools: bool,
        has_structured_output: bool,
    ) -> Tuple[LLMResponse, bool, Optional[str]]:
        """Execute primary model (with OpenRouter native fallback/ZDR) + 1-hop cascade escalation on errors."""
        work_req = req.model_copy(deep=True)
        work_req.model = route.selected_model
        if prov.provider_name == "openrouter":
            extra = dict(work_req.extra_body or {})
            if route.fallback_chain:
                extra.setdefault("models", [route.selected_model, *route.fallback_chain[:2]])
            if route.openrouter_suffix:
                extra.setdefault("awo_routing_suffix", route.openrouter_suffix)
            if route.require_zdr:
                extra["zdr"] = True
            if extra:
                work_req.extra_body = extra

        resp = await prov.complete(work_req)
        fail_sig = _response_needs_escalation(resp, has_tools=has_tools, has_structured_output=has_structured_output)
        if fail_sig is None or not route.escalate_model or route.escalate_model == route.selected_model:
            return resp, False, None

        esc_req = req.model_copy(deep=True)
        esc_req.model = route.escalate_model
        esc_resp = await prov.complete(esc_req)
        comb_usage = esc_resp.usage.model_copy(
            update={
                "prompt_tokens": resp.usage.prompt_tokens + esc_resp.usage.prompt_tokens,
                "completion_tokens": resp.usage.completion_tokens + esc_resp.usage.completion_tokens,
                "total_tokens": resp.usage.total_tokens + esc_resp.usage.total_tokens,
                "estimated_cost_usd": round(resp.usage.estimated_cost_usd + esc_resp.usage.estimated_cost_usd, 8),
            }
        )
        merged = esc_resp.model_copy(
            update={
                "usage": comb_usage,
                "latency_ms": round(resp.latency_ms + esc_resp.latency_ms, 2),
            }
        )
        return merged, True, fail_sig

    def close(self) -> None:
        self._ledger.close()
        self._catalog.close()
