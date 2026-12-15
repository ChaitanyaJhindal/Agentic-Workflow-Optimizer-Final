"""
Engine 2 Arch 5 Layer 1 & 2 (`<= 350L`):
100% Deterministic Hard Constraint & Policy Filter, DAG Criticality Profiler,
Optional `typesafe/jev-1.14` Non-Autoregressive Task Profiler, and Deterministic
2D Pareto-Band `Top-K=5` Shortlist Curator.
"""

from __future__ import annotations

import hashlib
import math
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from awo.ir.models import AgentNode, WorkflowGraph, WorkflowStats
from awo.optimizers.parallel_graph import compute_tarjan_sccs
from awo.optimizers.routing_models import CatalogModelSpec, CatalogSnapshot, NodeRoutingProfile, RoutingPolicyConfig, ShortlistEntry
from awo.providers.openrouter_catalog import estimate_catalog_cost_per_1k

_SIMPLE_HINTS = re.compile(r"\b(extract|parse|classify|categorize|label|tag|json|schema|boolean|format|intake|triage|filter|detect|validate)\b", re.IGNORECASE)
_HARD_HINTS = re.compile(r"\b(architect|prove|theorem|synthesize|deep\s+research|negotiate|legal\s+brief|multi-step|complex\s+strategy|code\s+review|reason\s+step)\b", re.IGNORECASE)
_REASONING_HINTS = re.compile(r"\b(reason|chain[-_\s]?of[-_\s]?thought|step[-_\s]?by[-_\s]?step|theorem|proof|multi[-_\s]?hop)\b", re.IGNORECASE)
_STRUCTURED_HINTS = re.compile(r"\b(json_schema|response_format|strict\s+json|return\s+json|structured\s+output)\b", re.IGNORECASE)


def compute_node_fingerprint(node: AgentNode) -> str:
    """Content-addressed fingerprint of node role, prompt, tools & gate status."""
    payload = "|".join([
        node.node_id, node.kind, str(node.is_validation_gate),
        (node.prompt.system_prompt or "")[:1200], (node.prompt.goal or "")[:300],
        ",".join(sorted(node.prompt.output_schema_fields or node.output_fields)),
        ",".join(sorted(t.name for t in node.tools)),
    ])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def score_deterministic_complexity(node: AgentNode, stats: WorkflowStats, *, in_retry_cycle: bool = False, fan_in: int = 0) -> Tuple[float, List[str]]:
    """Deterministic complexity scorer combining AST semantics, DAG criticality & telemetry."""
    text = f"{node.label} {node.prompt.system_prompt} {node.prompt.user_prompt_template} {node.prompt.goal or ''}"
    ns = stats.node_stats.get(node.node_id)
    score, reasons = 0.45, []

    simple_hits, hard_hits = len(_SIMPLE_HINTS.findall(text)), len(_HARD_HINTS.findall(text))
    if simple_hits > 0 and hard_hits == 0:
        score -= min(0.22, simple_hits * 0.06)
        reasons.append(f"syntactic_extraction_or_classification({simple_hits})")
    if hard_hits > 0:
        score += min(0.32, hard_hits * 0.12)
        reasons.append(f"deep_reasoning_markers({hard_hits})")

    if len(node.tools) >= 2:
        score += 0.12
        reasons.append(f"multi_tool_orchestration({len(node.tools)})")
    elif len(node.tools) == 0:
        score -= 0.05

    if node.is_validation_gate:
        score += 0.10
        reasons.append("validation_gate_precision_weight")
    if in_retry_cycle:
        score += 0.08
        reasons.append("inside_retry_cycle")
    if fan_in >= 2:
        score += 0.06
        reasons.append(f"dag_fan_in({fan_in})")

    if ns and ns.call_count >= 2:
        if ns.mean_completion_tokens <= 220:
            score -= 0.10
            reasons.append("concise_output_tokens")
        elif ns.mean_completion_tokens >= 900:
            score += 0.15
            reasons.append("long_form_generation")
        if ns.output_determinism_score >= 0.70:
            score -= 0.08
            reasons.append("high_empirical_determinism")

    return round(max(0.05, min(0.95, score)), 3), reasons


def _jev_classify_complexity(profile_hint: Dict[str, Any], jev_caller: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]) -> Optional[str]:
    """Optional TypeSafe JEV (`typesafe/jev-1.14`) fast-pass profiler with conservative tie-breaking."""
    questions = {
        "task_complexity": {
            "type": "score",
            "instructions": "Classify intrinsic task reasoning difficulty for model selection (Low, Medium, High).",
            "criteria": [
                "Low: Extraction, formatting, schema validation, narrow bounded mapping.",
                "Medium: Moderate interpretation, multi-criteria classification, or tool orchestration.",
                "High: Deep synthesis, multi-step reasoning, conflict arbitration, or high-stakes audits.",
            ],
        }
    }
    try:
        res = jev_caller(profile_hint, questions)
        ans = (res.get("answers") or {}).get("task_complexity") or {}
        probs = ans.get("probabilities") or {}
        if isinstance(probs, dict) and probs:
            order = {"high": 0, "medium": 1, "low": 2}
            best = max(probs.items(), key=lambda kv: (round(float(kv[1]), 6), -order.get(str(kv[0]).lower(), 3)))
            lbl = str(best[0]).lower()
            if lbl in ("low", "medium", "high"):
                return lbl
        if ans.get("score") is not None:
            return ("low", "medium", "high")[max(0, min(2, int(round(float(ans["score"])))))]
    except Exception:
        return None
    return None


def build_node_routing_profile(
    node: AgentNode, graph: WorkflowGraph, stats: WorkflowStats, *,
    effective_prompt_tokens: Optional[int] = None, cache_read_ratio: Optional[float] = None,
    cyclic_nodes: Optional[set[str]] = None, jev_caller: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]] = None,
    ledger: Optional[Any] = None, policy: Optional[RoutingPolicyConfig] = None,
) -> NodeRoutingProfile:
    """Build complete DAG-aware workload & capability profile for `node`."""
    pol = policy or RoutingPolicyConfig()
    if cyclic_nodes is None:
        _, _, _, cyclic_nodes = compute_tarjan_sccs([n.node_id for n in graph.nodes], graph.edges)

    fan_in = sum(1 for e in graph.edges if e.target_node == node.node_id)
    fan_out = sum(1 for e in graph.edges if e.source_node == node.node_id)
    in_cyc = node.node_id in cyclic_nodes
    ns = stats.node_stats.get(node.node_id)

    raw_p = int(ns.mean_prompt_tokens) if ns and ns.mean_prompt_tokens > 0 else max(300, node.prompt.estimated_prompt_tokens or 300)
    eff_p = max(128, int(effective_prompt_tokens)) if effective_prompt_tokens is not None else raw_p
    mean_c = int(ns.mean_completion_tokens) if ns and ns.mean_completion_tokens > 0 else max(120, node.model.max_tokens or 150)
    c_ratio = float(cache_read_ratio) if cache_read_ratio is not None else (float(ns.prefix_cacheable_ratio) * 0.5 if ns else 0.0)

    txt = f"{node.prompt.system_prompt} {node.prompt.user_prompt_template} {node.prompt.goal or ''}"
    req_tools = len(node.tools) > 0
    req_struct = bool(node.prompt.output_schema_fields or node.output_fields or _STRUCTURED_HINTS.search(txt))
    req_reason = bool(_REASONING_HINTS.search(txt)) and node.is_validation_gate
    req_ctx = max(1024, math.ceil(1.25 * max(raw_p, eff_p)) + max(mean_c, 256))
    req_out = max(128, math.ceil(1.25 * mean_c))

    det_score, signals = score_deterministic_complexity(node, stats, in_retry_cycle=in_cyc, fan_in=fan_in)
    band = "low" if det_score <= 0.42 else ("medium" if det_score <= 0.65 else "high")
    src, fp_hash = "deterministic", compute_node_fingerprint(node)

    if pol.enable_jev_profiler and jev_caller is not None:
        cached_band = ledger.get_jev_cache(fp_hash) if ledger is not None and hasattr(ledger, "get_jev_cache") else None
        if cached_band in ("low", "medium", "high"):
            band, src = cached_band, "jev"
        else:
            jev_band = _jev_classify_complexity({
                "node_id": node.node_id, "role": node.prompt.role or node.label,
                "system_preview": (node.prompt.system_prompt or "")[:500], "tools_count": len(node.tools),
                "is_validation_gate": node.is_validation_gate, "mean_prompt_tokens": raw_p, "mean_completion_tokens": mean_c,
            }, jev_caller)
            if jev_band in ("low", "medium", "high"):
                band, src = jev_band, "jev"
                if ledger is not None and hasattr(ledger, "put_jev_cache"):
                    ledger.put_jev_cache(fp_hash, band)

    return NodeRoutingProfile(
        node_id=node.node_id, node_fingerprint_hash=fp_hash, current_model_id=node.model.model_id or "openai/gpt-oss-120b",
        raw_prompt_tokens=raw_p, effective_prompt_tokens=eff_p, mean_completion_tokens=mean_c,
        cache_read_ratio=round(max(0.0, min(1.0, c_ratio)), 4), requires_tools=req_tools,
        requires_structured_output=req_struct, requires_reasoning=req_reason, required_context_tokens=req_ctx,
        required_max_output_tokens=req_out, dag_fan_in=fan_in, dag_fan_out=fan_out, in_retry_cycle=in_cyc,
        is_validation_gate=node.is_validation_gate, complexity_band=band, complexity_score=det_score,  # type: ignore[arg-type]
        complexity_source=src, signals=signals,  # type: ignore[arg-type]
    )


def _is_not_expiring(exp_date: Optional[str], now_utc: datetime, buffer_days: int) -> bool:
    s = str(exp_date or "").strip()
    if not s:
        return True
    try:
        dt = datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt > (now_utc + timedelta(days=buffer_days))
    except Exception:
        return True


def filter_eligible_models(
    snapshot: CatalogSnapshot, profile: NodeRoutingProfile, policy: RoutingPolicyConfig, *, now_utc: Optional[datetime] = None,
) -> List[CatalogModelSpec]:
    """100% deterministic hard capability, policy, deprecation & null-safe endpoint health filter."""
    now = now_utc or datetime.now(timezone.utc)
    req_mods = set(profile.required_input_modalities)
    eligible: List[CatalogModelSpec] = []
    for m in snapshot.models:
        if m.prompt_price_per_token_usd < 0.0 or m.completion_price_per_token_usd < 0.0:
            continue
        if not _is_not_expiring(m.expiration_date, now, policy.deprecation_buffer_days):
            continue
        if m.context_length < profile.required_context_tokens:
            continue
        if m.max_completion_tokens is not None and m.max_completion_tokens < profile.required_max_output_tokens:
            continue
        if "text" not in m.output_modalities or not req_mods.issubset(set(m.input_modalities)):
            continue
        params = set(m.supported_parameters)
        if profile.requires_tools and params and "tools" not in params:
            continue
        if profile.requires_structured_output and params and not ({"structured_outputs", "response_format"} & params):
            continue
        if profile.requires_reasoning and params and "reasoning" not in params:
            continue
        if policy.require_zdr and not m.zdr_supported:
            continue
        if m.endpoint_status == "down" or (m.uptime_pct_q is not None and m.uptime_pct_q < policy.min_uptime_pct):
            continue
        eligible.append(m)
    return sorted(eligible, key=lambda x: (x.canonical_slug, x.model_id))


def _pareto_layers(models: Sequence[CatalogModelSpec], profile: NodeRoutingProfile) -> Dict[str, int]:
    """Partition eligible models into exact 2D Pareto layers over (quantized cost_1k, quantized p50 latency)."""
    pts = {
        m.canonical_slug: (
            round(estimate_catalog_cost_per_1k(m, profile.effective_prompt_tokens, profile.mean_completion_tokens, profile.cache_read_ratio), 4),
            m.p50_latency_ms_q if m.p50_latency_ms_q is not None else 999900,
        )
        for m in models
    }
    remaining, layers, layer_idx = list(models), {}, 0
    while remaining:
        front = []
        for a in remaining:
            ca, la = pts[a.canonical_slug]
            if not any(b.canonical_slug != a.canonical_slug and pts[b.canonical_slug][0] <= ca and pts[b.canonical_slug][1] <= la and (pts[b.canonical_slug][0] < ca or pts[b.canonical_slug][1] < la) for b in remaining):
                front.append(a)
        for m in front:
            layers[m.canonical_slug] = layer_idx
        fset = {m.canonical_slug for m in front}
        remaining = [m for m in remaining if m.canonical_slug not in fset]
        layer_idx += 1
    return layers


def curate_pareto_shortlist(
    eligible: Sequence[CatalogModelSpec], profile: NodeRoutingProfile, policy: RoutingPolicyConfig, *, baseline_spec: Optional[CatalogModelSpec] = None,
) -> List[ShortlistEntry]:
    """Select deterministic Pareto-diverse Top-K finalists without hardcoding any model ID."""
    if not eligible:
        return []
    layers = _pareto_layers(eligible, profile)
    _cost_q = lambda m: round(estimate_catalog_cost_per_1k(m, profile.effective_prompt_tokens, profile.mean_completion_tokens, profile.cache_read_ratio), 4)
    _lat_q = lambda m: m.p50_latency_ms_q if m.p50_latency_ms_q is not None else 999900
    ranked_cost = sorted(eligible, key=lambda m: (_cost_q(m), layers[m.canonical_slug], _lat_q(m), -(m.p50_tps_q or 0), m.canonical_slug))
    ranked_par = sorted(eligible, key=lambda m: (layers[m.canonical_slug], _cost_q(m), _lat_q(m), -(m.p50_tps_q or 0), m.canonical_slug))

    chosen: List[ShortlistEntry] = []
    seen: set[str] = set()
    base_c = _cost_q(baseline_spec) if baseline_spec is not None else _cost_q(ranked_cost[-1])

    def _add(m: CatalogModelSpec, role: str) -> None:
        if len(chosen) >= policy.top_k or m.canonical_slug in seen:
            return
        seen.add(m.canonical_slug)
        chosen.append(ShortlistEntry(spec=m, band_role=role, pareto_layer=layers.get(m.canonical_slug, 0), projected_cost_per_1k_usd_q=_cost_q(m), projected_p50_ms_q=_lat_q(m)))  # type: ignore[arg-type]

    n_tot = len(ranked_cost)
    _add(ranked_cost[0], "cheapest_viable")
    _add(ranked_cost[min(n_tot - 1, max(0, int(n_tot * 0.30)))], "budget_balanced")
    _add(ranked_cost[min(n_tot - 1, max(0, int(n_tot * 0.60)))], "mid_tier")
    speed_pool = sorted([m for m in eligible if _cost_q(m) <= max(base_c * 1.05, 0.0001)], key=lambda m: (_lat_q(m), -(m.p50_tps_q or 0), _cost_q(m), m.canonical_slug))
    if speed_pool:
        _add(speed_pool[0], "speed_leader")
    if baseline_spec is not None and any(m.canonical_slug == baseline_spec.canonical_slug for m in eligible):
        _add(baseline_spec, "baseline")
    for m in ranked_par:
        if len(chosen) >= policy.top_k:
            break
        _add(m, "pareto_fill")
    return chosen
