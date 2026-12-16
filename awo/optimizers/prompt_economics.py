"""
Engine 4 Grounded KV-Cache Input/Decode Economics, TTFT/TPOT Physics & CCoT Safety (`<= 215L`).
Replaces uncached prefix assumptions and magic `tok_pct * 0.4` latency scaling with
CatalogSnapshot / provider cache-read pricing, batched prefill vs sequential decode math,
and CCoT/TALE small-model quantitative safety exclusions.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional, Tuple

from awo.ir.models import AgentNode, WorkflowStats
from awo.optimizers.routing_shortlist import score_deterministic_complexity
from awo.providers.base import MODEL_PRICING_CATALOG

# Documented provider published cache-read discount ratios used ONLY when live
# CatalogModelSpec.cache_read_price_per_token_usd is unavailable.
# OpenAI/OpenRouter/Groq match `awo/providers/base.py:212` (0.50); Gemini 75% discount (0.25);
# Anthropic 90% prompt caching discount (0.10).
PROVIDER_DEFAULT_CACHE_READ_RATIOS: Dict[str, float] = {
    "anthropic": 0.10,
    "gemini": 0.25,
    "google": 0.25,
    "openai": 0.50,
    "openrouter": 0.50,
    "groq": 0.50,
    "openai_compatible": 0.50,
}

# Batched GEMM prefill vs HBM memory-bandwidth sequential decode throughput ratio, plus nominal
# hardware TPS references used only when CatalogSnapshot p50_tps_q & span telemetry are absent.
PREFILL_TO_DECODE_SPEEDUP = 8.0
MODEL_TIER_NOMINAL_TPS: Dict[str, float] = {"light": 120.0, "medium": 80.0, "heavy": 55.0}

# Engineering safety bounds gating decode verbosity optimization & CCoT quantitative protection.
MIN_VERBOSITY_CALLS_BOUND = 5
VERBOSITY_TOKEN_THRESHOLD = 300
DECODE_SHARE_THRESHOLD = 0.65

_QUANT_HINTS_RE = re.compile(
    r"\b(?:calculat(?:e|ion)|comput(?:e|ation)|math|arithmetic|formula|tax|total|sum|"
    r"margin|rate|percentage|ratio|discount|invoice\s+amount)\b|%",
    re.IGNORECASE,
)
_LIGHT_MODEL_RE = re.compile(r"(?:nano|mini|flash-lite|haiku|8b|7b|3b|20b)", re.IGNORECASE)


def _infer_provider_key(model_id: str, provider_hint: str = "") -> str:
    low_m = (model_id or "").lower()
    low_p = (provider_hint or "").lower()
    if "anthropic" in low_p or "claude" in low_m:
        return "anthropic"
    if "gemini" in low_p or "google" in low_p or "gemini" in low_m:
        return "gemini"
    if "groq" in low_p or low_m.startswith(("llama-", "qwen/", "moonshotai/")):
        return "groq"
    if "openai" in low_p or low_m.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    return "openrouter"


def _infer_tier(model_id: str) -> str:
    low = (model_id or "").lower()
    if _LIGHT_MODEL_RE.search(low):
        return "light"
    if any(t in low for t in ("pro", "opus", "120b", "gpt-5", "sonnet-4", "o1", "o3")):
        return "heavy"
    return "medium"


def resolve_model_rates(
    model_id: str,
    provider_hint: str = "",
    catalog_snapshot: Optional[Any] = None,
) -> Dict[str, Any]:
    """Resolve exact per-token input, cache-read, and output rates plus p50 TPS."""
    m_id = str(model_id or "openai/gpt-oss-120b")
    prov = _infer_provider_key(m_id, provider_hint)

    if catalog_snapshot is not None and getattr(catalog_snapshot, "models", None):
        for spec in catalog_snapshot.models:
            if m_id in (spec.model_id, spec.canonical_slug) or spec.model_id.endswith(f"/{m_id}"):
                in_rate = float(spec.prompt_price_per_token_usd or 0.0)
                out_rate = float(spec.completion_price_per_token_usd or 0.0)
                c_rate = (
                    float(spec.cache_read_price_per_token_usd)
                    if spec.cache_read_price_per_token_usd is not None
                    else in_rate * PROVIDER_DEFAULT_CACHE_READ_RATIOS.get(prov, 0.50)
                )
                return {
                    "in_rate": in_rate,
                    "cache_read_rate": c_rate,
                    "out_rate": out_rate,
                    "p50_tps": float(spec.p50_tps_q or 0.0),
                    "reasoning_tier": spec.legacy_tier or _infer_tier(m_id),
                    "pricing_source": "catalog_snapshot",
                    "provider_key": prov,
                }

    spec = MODEL_PRICING_CATALOG.get(m_id)
    if spec is not None:
        in_rate = float(spec.input_price_per_million_usd) / 1_000_000.0
        out_rate = float(spec.output_price_per_million_usd) / 1_000_000.0
        tier = str(spec.reasoning_tier or _infer_tier(m_id))
        src = "static_catalog"
    else:
        in_rate, out_rate = 0.25 / 1_000_000.0, 0.75 / 1_000_000.0
        tier = _infer_tier(m_id)
        src = "fallback_catalog"

    cache_read_rate = in_rate * PROVIDER_DEFAULT_CACHE_READ_RATIOS.get(prov, 0.50)
    return {
        "in_rate": in_rate,
        "cache_read_rate": cache_read_rate,
        "out_rate": out_rate,
        "p50_tps": 0.0,
        "reasoning_tier": tier,
        "pricing_source": src,
        "provider_key": prov,
    }


def compute_kv_and_decode_cost_delta_1k(
    rates: Dict[str, Any],
    mean_prompt_tokens: float,
    mean_completion_tokens: float,
    saved_in_tokens: int,
    saved_out_tokens: int,
    prefix_cacheable_ratio: float = 0.0,
) -> Tuple[float, float, float]:
    """Compute KV-cache-adjusted 1k-run input + decode baseline, projected, and savings USD."""
    r_cache = max(0.0, min(1.0, float(prefix_cacheable_ratio)))
    p_in = float(rates["in_rate"])
    p_c = float(rates["cache_read_rate"])
    p_out = float(rates["out_rate"])

    eff_in_rate = ((1.0 - r_cache) * p_in) + (r_cache * p_c)
    t_in = max(0.0, float(mean_prompt_tokens))
    t_out = max(0.0, float(mean_completion_tokens))
    new_in = max(1.0, t_in - float(saved_in_tokens)) if t_in > 0 else 0.0
    new_out = max(1.0, t_out - float(saved_out_tokens)) if t_out > 0 else 0.0

    base_1k = 1000.0 * (t_in * eff_in_rate + t_out * p_out)
    new_1k = 1000.0 * (new_in * eff_in_rate + new_out * p_out)
    sav_1k = max(0.0, base_1k - new_1k)
    return round(base_1k, 8), round(new_1k, 8), round(sav_1k, 8)


def compute_ttft_tpot_latency_delta_pct(
    rates: Dict[str, Any],
    mean_prompt_tokens: float,
    mean_completion_tokens: float,
    saved_in_tokens: int,
    saved_out_tokens: int,
    prefix_cacheable_ratio: float = 0.0,
    obs_latency_ms: float = 0.0,
) -> Tuple[float, Dict[str, float]]:
    """Decompose TTFT prefill (`(1-r)*T_in/S_pref`) + TPOT decode (`T_out/S_dec`) latency delta."""
    r_cache = max(0.0, min(1.0, float(prefix_cacheable_ratio)))
    t_in = max(0.0, float(mean_prompt_tokens))
    t_out = max(0.0, float(mean_completion_tokens))
    uncached_in = (1.0 - r_cache) * t_in

    if float(rates.get("p50_tps") or 0.0) > 0:
        s_dec = float(rates["p50_tps"])
    elif obs_latency_ms > 0 and (uncached_in > 0 or t_out > 0):
        raw_tps = (uncached_in / PREFILL_TO_DECODE_SPEEDUP + t_out) / max(0.005, obs_latency_ms / 1000.0)
        s_dec = max(25.0, min(220.0, raw_tps))
    else:
        s_dec = MODEL_TIER_NOMINAL_TPS.get(str(rates.get("reasoning_tier") or "medium"), 80.0)

    s_pref = PREFILL_TO_DECODE_SPEEDUP * s_dec
    base_pref_s = uncached_in / s_pref
    base_dec_s = t_out / s_dec
    d_pref_s = max(0.0, (1.0 - r_cache) * float(saved_in_tokens)) / s_pref
    d_dec_s = max(0.0, float(saved_out_tokens)) / s_dec

    denom_s = max(obs_latency_ms / 1000.0 if obs_latency_ms > 0 else 0.0, base_pref_s + base_dec_s, 1e-6)
    pct = round(max(0.0, min(85.0, ((d_pref_s + d_dec_s) / denom_s) * 100.0)), 2)
    return pct, {
        "prefill_delta_ms": round(d_pref_s * 1000.0, 2),
        "decode_delta_ms": round(d_dec_s * 1000.0, 2),
        "decode_tps": round(s_dec, 1),
        "prefill_tps": round(s_pref, 1),
    }


def estimate_tale_decode_budget(
    mean_completion_tokens: float,
    complexity_score: float,
    *,
    p95_completion_tokens: int = 0,
) -> Tuple[int, int]:
    """TALE-EP (Han et al., ACL 2025) complexity-adjusted decode target & conservative savings."""
    del p95_completion_tokens
    if complexity_score >= 0.65 or mean_completion_tokens <= 0:
        return 0, 0
    frac = max(0.10, min(0.30, 0.30 - 0.30 * max(0.0, float(complexity_score))))
    saved_out = min(180, max(16, int(round(mean_completion_tokens * frac))))
    saved_out = min(saved_out, int(mean_completion_tokens * 0.35))
    target_tok = max(32, int(round(mean_completion_tokens - saved_out)))
    return target_tok, saved_out


def is_decode_verbosity_eligible(
    node: AgentNode,
    stats: WorkflowStats,
    signals: Dict[str, Any],
    rates: Optional[Dict[str, Any]] = None,
    *,
    effective_model_id: Optional[str] = None,
) -> Tuple[bool, str]:
    """CCoT/TALE exclusion guard: block validator gates, high complexity, creative temp, & light-model math."""
    if node.is_validation_gate:
        return False, "excluded_validation_gate"
    ns = stats.node_stats.get(node.node_id)
    calls = max(int(signals.get("calls") or 0), int(ns.call_count if ns else 0))
    if calls < MIN_VERBOSITY_CALLS_BOUND:
        return False, "insufficient_calls"

    mean_ct = float(signals.get("mean_completion_tokens") or (ns.mean_completion_tokens if ns else 0.0))
    mean_pt = float(ns.mean_prompt_tokens if ns and ns.mean_prompt_tokens > 0 else node.prompt.estimated_prompt_tokens or 150.0)
    r_map = rates or resolve_model_rates(effective_model_id or node.model.model_id, node.model.provider)
    in_c = mean_pt * float(r_map["in_rate"])
    out_c = mean_ct * float(r_map["out_rate"])
    dec_share = out_c / max(1e-12, in_c + out_c)
    if mean_ct < VERBOSITY_TOKEN_THRESHOLD and dec_share < DECODE_SHARE_THRESHOLD:
        return False, "not_decode_heavy"

    comp_score, _ = score_deterministic_complexity(node, stats)
    if comp_score >= 0.65:
        return False, "excluded_high_complexity"
    if node.model.temperature is not None and node.model.temperature > 0.3:
        return False, "excluded_creative_temperature"

    base_tier = str(r_map.get("reasoning_tier") or _infer_tier(node.model.model_id))
    eff_tier = _infer_tier(effective_model_id) if effective_model_id else base_tier
    if "light" in (base_tier, eff_tier, _infer_tier(node.model.model_id)):
        prompt_txt = f"{node.label} {node.prompt.system_prompt} {node.prompt.user_prompt_template}"
        if _QUANT_HINTS_RE.search(prompt_txt):
            return False, "excluded_light_quantitative_guard"

    return True, "eligible_decode_verbosity"
