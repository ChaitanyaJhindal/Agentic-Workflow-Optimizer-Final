"""
Engine 2: FrugalGPT / RouteLLM-Inspired Complexity-Scored Pareto Model Routing & Cascading.
Uses active provider pricing catalog (`groq` default or `openrouter` switch).
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from awo.ir.models import AgentNode, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.providers.base import MODEL_PRICING_CATALOG, ModelPricing, estimate_cost_usd

_SIMPLE_HINTS = re.compile(
    r"\b(extract|parse|classify|categorize|label|tag|json|schema|boolean|format|intake|triage|filter|detect|validate)\b",
    re.IGNORECASE,
)
_HARD_HINTS = re.compile(
    r"\b(architect|prove|theorem|synthesize|deep\s+research|negotiate|legal\s+brief|multi-step|complex\s+strategy|code\s+review)\b",
    re.IGNORECASE,
)


def score_task_complexity(node: AgentNode, stats: WorkflowStats) -> Tuple[float, Dict[str, Any]]:
    """
    Score task complexity in `[0.0, 1.0]` combining prompt semantics, tool usage,
    output structure, and empirical telemetry determinism/length.
    """
    text = f"{node.label} {node.prompt.system_prompt} {node.prompt.user_prompt_template} {node.prompt.goal or ''}"
    ns = stats.node_stats.get(node.node_id)

    score = 0.45
    reasons: List[str] = []

    simple_hits = len(_SIMPLE_HINTS.findall(text))
    hard_hits = len(_HARD_HINTS.findall(text))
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

    clamped = round(max(0.05, min(0.95, score)), 3)
    return clamped, {"complexity_score": clamped, "signals": reasons}


def _provider_models(provider: str) -> List[ModelPricing]:
    return sorted(
        [m for m in MODEL_PRICING_CATALOG.values() if m.provider == provider and m.actively_hosted],
        key=lambda m: m.input_price_per_million_usd + m.output_price_per_million_usd,
    )


def analyze_model_routing(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    *,
    provider: str = "groq",
) -> List[OptimizationCandidate]:
    """Propose cost-optimal direct downgrade or 2-tier FrugalGPT cascade routing per node."""
    candidates: List[OptimizationCandidate] = []
    pool = _provider_models(provider)
    if len(pool) < 2:
        return candidates

    cheapest = pool[0]
    light_models = [m for m in pool if m.reasoning_tier == "light"]
    med_models = [m for m in pool if m.reasoning_tier == "medium"]
    fast_target = light_models[0] if light_models else cheapest
    mid_target = med_models[0] if med_models else fast_target

    for node in graph.nodes:
        if node.kind == "deterministic":
            continue
        cur_id = node.model.model_id
        cur_spec = MODEL_PRICING_CATALOG.get(cur_id)
        if cur_spec is not None and cur_spec.provider != provider:
            # Map cost baseline smoothly when repo authored for another SDK but routed through active provider
            cur_spec = None

        ns = stats.node_stats.get(node.node_id)
        p_tok = int(ns.mean_prompt_tokens) if ns and ns.mean_prompt_tokens > 0 else max(300, node.prompt.estimated_prompt_tokens or 300)
        c_tok = int(ns.mean_completion_tokens) if ns and ns.mean_completion_tokens > 0 else 150
        cur_cost_1k = estimate_cost_usd(cur_id, p_tok, c_tok) * 1000.0
        if cur_cost_1k <= 0:
            continue

        complexity, comp_ev = score_task_complexity(node, stats)

        target_spec: Optional[ModelPricing] = None
        strategy = "direct_tier_route"
        cascade_fallback_rate = 0.0

        if complexity <= 0.42:
            target_spec = fast_target
            strategy = "direct_fast_route"
        elif complexity <= 0.65:
            # FrugalGPT 2-stage cascade: try fast_target, escalate ~15% uncertain/invalid calls to cur_id/mid
            target_spec = fast_target if fast_target.model_id != cur_id else mid_target
            strategy = "frugalgpt_cascade"
            cascade_fallback_rate = 0.15
        else:
            # Complex node: only consider balanced medium tier if current is expensive heavy tier
            if mid_target.model_id != cur_id and (cur_spec is None or cur_spec.reasoning_tier == "heavy"):
                eff_mid_1k = estimate_cost_usd(mid_target.model_id, p_tok, c_tok) * 1000.0
                if eff_mid_1k < cur_cost_1k * 0.75:
                    target_spec = mid_target
                    strategy = "pareto_medium_route"

        if target_spec is None or target_spec.model_id == cur_id:
            continue

        target_1k = estimate_cost_usd(target_spec.model_id, p_tok, c_tok) * 1000.0
        eff_1k = (1.0 - cascade_fallback_rate) * target_1k + cascade_fallback_rate * cur_cost_1k
        if eff_1k >= cur_cost_1k * 0.88:
            continue

        cost_pct = round(((cur_cost_1k - eff_1k) / cur_cost_1k) * 100.0, 2)
        sav_1k = round(cur_cost_1k - eff_1k, 6)
        lat_pct = 25.0 if target_spec.reasoning_tier == "light" else 12.0

        candidates.append(
            OptimizationCandidate(
                candidate_id=f"route_{node.node_id}",
                dimension="model_routing",
                title=f"Route '{node.node_id}' ({cur_id} -> {target_spec.model_id} via {strategy})",
                description=(
                    f"Task complexity score {complexity:.2f} qualifies '{node.node_id}' for {strategy} "
                    f"saving {cost_pct:.1f}% inference cost while checking schema/confidence invariants."
                ),
                target_nodes=[node.node_id],
                estimated_latency_reduction_pct=lat_pct,
                estimated_token_reduction_pct=0.0,
                estimated_cost_reduction_pct=cost_pct,
                estimated_savings_usd_per_1k_runs=sav_1k,
                confidence=round(0.92 - complexity * 0.25, 3),
                risk_level="low" if complexity <= 0.42 else "medium",
                requires_shadow_validation=True,
                codemod_specs=[
                    {
                        "type": "model_swap",
                        "node_id": node.node_id,
                        "source_file": node.source_file,
                        "from_model": cur_id,
                        "to_model": target_spec.model_id,
                        "strategy": strategy,
                        "cascade_fallback_model": cur_id if cascade_fallback_rate > 0 else None,
                    }
                ],
                evidence={
                    **comp_ev,
                    "strategy": strategy,
                    "cascade_fallback_rate": cascade_fallback_rate,
                    "baseline_cost_per_1k_usd": round(cur_cost_1k, 6),
                    "projected_cost_per_1k_usd": round(eff_1k, 6),
                },
            )
        )

    return candidates
