"""
Engine 5: Topology Optimization — Rule-to-Code Compilation, Pass-Through Pruning,
Compiler-Grade Exact DP Consolidation (Arch 5), and AgentPrune (`<= 175L`).
"""

from __future__ import annotations

import re
from typing import List, Optional, Tuple, Union

from awo.ir.models import AgentNode, ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.agent_prune import analyze_agent_prune
from awo.optimizers.consolidation_dp import analyze_agent_consolidation
from awo.optimizers.consolidation_models import ConsolidationConfig, ConsolidationPlan
from awo.optimizers.routing_models import CatalogSnapshot
from awo.providers.base import BaseLLMProvider, estimate_cost_usd

_RULE_HINTS = re.compile(
    r"\b(?:if\s+\w+\s*[<>]=?|exact\s+arithmetic|arithmetic\s+formula|regex|lookup\s+table|exact\s+match|rule-based)\b",
    re.IGNORECASE,
)
_PASSTHROUGH_HINTS = re.compile(
    r"\b(format\s+only|pass\s+through|reformat|wrap\s+in\s+json|echo|forward\s+the)\b",
    re.IGNORECASE,
)


def _node_tokens(node: AgentNode, stats: WorkflowStats) -> tuple[float, float]:
    ns = stats.node_stats.get(node.node_id)
    if ns and ns.mean_total_tokens > 0:
        return ns.mean_prompt_tokens, ns.mean_completion_tokens
    return float(max(120, node.prompt.estimated_prompt_tokens or 150)), 80.0


def analyze_topology(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    max_context_fraction: float = 0.60,
    config: Optional[ConsolidationConfig] = None,
    catalog_snapshot: Optional[CatalogSnapshot] = None,
    llm_provider: Optional[BaseLLMProvider] = None,
    return_plan: bool = False,
    enable_pruning_and_rules: bool = True,
    enable_consolidation: bool = True,
    exclude_nodes: Optional[set[str]] = None,
) -> Union[List[OptimizationCandidate], Tuple[List[OptimizationCandidate], ConsolidationPlan]]:
    """Identify rule compilations, pass-through prunes, exact DP consolidations, and AgentPrune."""
    candidates: List[OptimizationCandidate] = []
    already_targeted: set[str] = set(exclude_nodes or ())

    # 1. Deterministic Rule-to-Code Compilation & Pass-Through Pruning
    if enable_pruning_and_rules:
        for node in graph.nodes:
            if node.kind == "deterministic" or node.node_id in already_targeted:
                continue
            p_tok, c_tok = _node_tokens(node, stats)
            ns = stats.node_stats.get(node.node_id)
            sys_txt = f"{node.label} {node.prompt.system_prompt} {node.prompt.goal or ''}"
            cur_model = node.model.model_id or "openai/gpt-oss-120b"
            base_1k = estimate_cost_usd(cur_model, int(p_tok), int(c_tok)) * 1000.0

            uniq_p = getattr(ns, "unique_prompt_count", None) if ns is not None else None
            stat_det = (
                ns is not None
                and ns.call_count >= 15
                and (uniq_p is None or uniq_p == 0 or uniq_p >= 10)
                and ns.output_determinism_score >= 0.90
                and c_tok <= 80
            )
            can_compile = (not node.is_validation_gate) and len(node.tools) == 0
            is_rule_candidate = can_compile and (bool(_RULE_HINTS.search(sys_txt)) or stat_det)
            is_passthrough = can_compile and bool(_PASSTHROUGH_HINTS.search(sys_txt)) and p_tok <= 200 and c_tok <= 120

            if is_rule_candidate:
                already_targeted.add(node.node_id)
                candidates.append(
                    OptimizationCandidate(
                        candidate_id=f"topo_rule_{node.node_id}",
                        dimension="topology",
                        title=f"Compile deterministic rule node '{node.node_id}' from LLM to Python",
                        description=(
                            f"Node '{node.node_id}' exhibits rule-based/high-determinism behavior "
                            f"(~{c_tok:.0f} completion tokens). Compiling to deterministic code eliminates 100% LLM cost."
                        ),
                        target_nodes=[node.node_id],
                        estimated_latency_reduction_pct=90.0,
                        estimated_token_reduction_pct=100.0,
                        estimated_cost_reduction_pct=100.0,
                        estimated_savings_usd_per_1k_runs=round(base_1k, 6),
                        confidence=0.80,
                        risk_level="medium",
                        requires_shadow_validation=True,
                        codemod_specs=[{"type": "compile_deterministic", "node_id": node.node_id, "source_file": node.source_file}],
                        evidence={"subtype": "deterministic_compile", "mean_completion_tokens": c_tok},
                    )
                )
            elif is_passthrough:
                already_targeted.add(node.node_id)
                candidates.append(
                    OptimizationCandidate(
                        candidate_id=f"topo_prune_{node.node_id}",
                        dimension="topology",
                        title=f"Prune pass-through LLM wrapper '{node.node_id}'",
                        description="Trivial formatter/passthrough LLM call can be folded into upstream schema serialization.",
                        target_nodes=[node.node_id],
                        estimated_latency_reduction_pct=85.0,
                        estimated_token_reduction_pct=100.0,
                        estimated_cost_reduction_pct=100.0,
                        estimated_savings_usd_per_1k_runs=round(base_1k, 6),
                        confidence=0.76,
                        risk_level="medium",
                        requires_shadow_validation=True,
                        codemod_specs=[{"type": "prune_passthrough", "node_id": node.node_id, "source_file": node.source_file}],
                        evidence={"subtype": "prune_passthrough"},
                    )
                )

    # 2. Flag-Free Mathematically Idempotent Exact Global Bellman DP Consolidation (Arch 5)
    eff_cfg = config or ConsolidationConfig(max_context_fraction=max_context_fraction)
    if enable_consolidation:
        cons_cands, cons_plan = analyze_agent_consolidation(
            graph,
            stats,
            traces,
            config=eff_cfg,
            exclude_nodes=already_targeted,
            catalog_snapshot=catalog_snapshot,
            llm_provider=llm_provider,
        )
        candidates.extend(cons_cands)
    else:
        cons_plan = ConsolidationPlan(workflow_id=graph.workflow_id, status="already_optimal")

    # 3. AgentPrune Spatio-Temporal Redundant Edge & Late-Round Pruning
    if enable_pruning_and_rules:
        candidates.extend(analyze_agent_prune(graph, stats, traces, exclude_nodes=already_targeted))
    return (candidates, cons_plan) if return_plan else candidates
