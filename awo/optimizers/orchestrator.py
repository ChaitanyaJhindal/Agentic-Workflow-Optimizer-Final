"""
Cross-Engine Optimization Orchestrator:
Synthesizes candidates from all 6 research-grade engines, resolves conflicts,
extracts the Non-Dominated Pareto Frontier, and builds an ROI-ranked OptimizationPlan.
"""

from __future__ import annotations

import uuid
from typing import Any, Callable, Dict, List, Optional

from awo.ir.models import (
    ExecutionTrace,
    OptimizationCandidate,
    OptimizationPlan,
    WorkflowGraph,
    WorkflowStats,
)
from awo.optimizers.caching import analyze_caching_opportunities
from awo.optimizers.context_bloat import analyze_context_bloat
from awo.optimizers.handoff import analyze_data_handoffs
from awo.optimizers.model_routing import analyze_model_routing
from awo.optimizers.parallelization import analyze_parallelization
from awo.optimizers.prompt_opt import analyze_prompt_optimization
from awo.optimizers.topology import analyze_topology
from awo.providers.base import BaseLLMProvider


def detect_plan_conflicts(candidates: List[OptimizationCandidate]) -> List[Dict[str, Any]]:
    """Detect incompatible optimizations targeting the same node (e.g., rule compilation vs routing)."""
    conflicts: List[Dict[str, Any]] = []
    eliminated_nodes: Dict[str, str] = {}
    consolidated_nodes: Dict[str, str] = {}

    for c in candidates:
        sub = (c.evidence or {}).get("subtype")
        if sub in ("deterministic_compile", "prune_passthrough"):
            for nid in c.target_nodes:
                eliminated_nodes[nid] = c.candidate_id
        elif sub == "dp_chain_consolidation":
            for nid in c.target_nodes:
                consolidated_nodes[nid] = c.candidate_id

    def _link(cid_a: str, cid_b: str, reason: str, c_type: str) -> None:
        conflicts.append({"candidate_ids": [cid_a, cid_b], "reason": reason, "conflict_type": c_type})
        for c in candidates:
            if c.candidate_id == cid_a and cid_b not in c.conflicts_with:
                c.conflicts_with.append(cid_b)
            elif c.candidate_id == cid_b and cid_a not in c.conflicts_with:
                c.conflicts_with.append(cid_a)

    for c in candidates:
        sub = (c.evidence or {}).get("subtype")
        if sub not in ("deterministic_compile", "prune_passthrough"):
            for nid in c.target_nodes:
                if nid in eliminated_nodes:
                    _link(
                        eliminated_nodes[nid],
                        c.candidate_id,
                        f"Node '{nid}' compiled/pruned by '{eliminated_nodes[nid]}' cannot also receive '{c.candidate_id}'.",
                        "eliminated_node_conflict",
                    )
        if sub != "dp_chain_consolidation" and c.dimension in ("model_routing", "parallelization", "data_handoff", "context_bloat"):
            seen_cons: set[str] = set()
            for nid in c.target_nodes:
                if nid in consolidated_nodes:
                    cons_id = consolidated_nodes[nid]
                    if cons_id not in seen_cons:
                        seen_cons.add(cons_id)
                        _link(
                            cons_id,
                            c.candidate_id,
                            f"Node '{nid}' consolidated by '{cons_id}' conflicts with '{c.candidate_id}'.",
                            "consolidation_overlap",
                        )

    by_id = {c.candidate_id: c for c in candidates}
    ctx_cands = [c for c in candidates if c.dimension == "context_bloat"]
    for cc in ctx_cands:
        csub = (cc.evidence or {}).get("subtype")
        for nid in cc.target_nodes:
            if csub == "ctx_prefix_sabotage" and f"cache_prefix_{nid}" in by_id:
                _link(cc.candidate_id, f"cache_prefix_{nid}", f"Empirical prefix analysis supersedes static prefix heuristic on '{nid}'.", "prefix_overlap")
            if csub in ("ctx_rule_dedup", "ctx_branch_scope") and f"prompt_opt_{nid}" in by_id:
                _link(cc.candidate_id, f"prompt_opt_{nid}", f"Rule/branch context pruning overlaps prompt compression on '{nid}'.", "prompt_overlap")
            if csub in ("ctx_dead_context", "ctx_turn_masking"):
                overlap_fields = set((cc.evidence or {}).get("overlapping_fields") or [])
                if f"handoff_artifact_{nid}" in by_id:
                    _link(cc.candidate_id, f"handoff_artifact_{nid}", f"Dead/masked payload overlaps artifact offload on '{nid}'.", "handoff_overlap")
                for hc in candidates:
                    if hc.candidate_id.startswith("handoff_proj_") and nid in hc.target_nodes:
                        pruned = set((hc.evidence or {}).get("pruned_fields") or [])
                        if overlap_fields & pruned:
                            _link(cc.candidate_id, hc.candidate_id, f"Dead context overlaps handoff projection on '{nid}'.", "handoff_field_overlap")

    return conflicts


def select_pareto_candidates(candidates: List[OptimizationCandidate]) -> List[str]:
    """
    Compute non-dominated Pareto frontier over:
      (maximize savings_usd_per_1k_runs, maximize latency_reduction_pct, minimize risk_rank).
    """
    if not candidates:
        return []
    risk_map = {"low": 0, "medium": 1, "high": 2}
    frontier: List[str] = []

    for a in candidates:
        ra = risk_map[a.risk_level]
        dominated = False
        for b in candidates:
            if a.candidate_id == b.candidate_id:
                continue
            rb = risk_map[b.risk_level]
            no_worse = (
                b.estimated_savings_usd_per_1k_runs >= a.estimated_savings_usd_per_1k_runs
                and b.estimated_latency_reduction_pct >= a.estimated_latency_reduction_pct
                and rb <= ra
            )
            strictly_better = (
                b.estimated_savings_usd_per_1k_runs > a.estimated_savings_usd_per_1k_runs
                or b.estimated_latency_reduction_pct > a.estimated_latency_reduction_pct
                or rb < ra
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(a.candidate_id)
    return frontier


class OptimizationOrchestrator:
    """Runs all 7 AWO optimization engines and synthesizes a non-dominated ROI plan."""

    def build_plan(
        self,
        graph: WorkflowGraph,
        stats: WorkflowStats,
        traces: Optional[List[ExecutionTrace]] = None,
        *,
        provider: str = "groq",
        monthly_run_volume: int = 100_000,
        reflect_fn: Optional[Callable[[str, str], str]] = None,
        llm_provider: Optional[BaseLLMProvider] = None,
        use_llm_reasoning: bool = True,
        max_context_passes: int = 3,
    ) -> OptimizationPlan:
        tr_list = list(traces or [])

        all_cands: List[OptimizationCandidate] = []
        all_cands.extend(analyze_caching_opportunities(graph, stats, tr_list, provider=provider))
        all_cands.extend(analyze_model_routing(graph, stats, provider=provider))
        all_cands.extend(analyze_parallelization(graph, stats))
        all_cands.extend(analyze_prompt_optimization(graph, stats, reflect_fn=reflect_fn))
        all_cands.extend(analyze_topology(graph, stats))
        all_cands.extend(analyze_data_handoffs(graph, stats, tr_list))
        ctx_cands, ctx_report = analyze_context_bloat(
            graph,
            stats,
            tr_list,
            provider=provider,
            llm_provider=llm_provider,
            use_llm_reasoning=use_llm_reasoning,
            max_passes=max_context_passes,
        )
        all_cands.extend(ctx_cands)

        conflicts = detect_plan_conflicts(all_cands)

        # Rank by ROI value (USD saved per 1k runs + latency bonus weighted by confidence)
        all_cands.sort(
            key=lambda c: (
                round(c.estimated_savings_usd_per_1k_runs * 100.0 + c.estimated_latency_reduction_pct * 0.5, 4)
                * c.confidence
            ),
            reverse=True,
        )

        # Exclude conflicting lower-ROI candidates from non-dominated bundle projection
        chosen_ids: set[str] = set()
        blocked_ids: set[str] = set()
        non_conflicting: List[OptimizationCandidate] = []
        for c in all_cands:
            if c.candidate_id in blocked_ids:
                continue
            chosen_ids.add(c.candidate_id)
            blocked_ids.update(c.conflicts_with)
            non_conflicting.append(c)

        pareto_ids = select_pareto_candidates(non_conflicting)
        sav_1k_total = sum(c.estimated_savings_usd_per_1k_runs for c in non_conflicting)
        monthly_sav = round(sav_1k_total * (monthly_run_volume / 1000.0), 2)

        by_dim: Dict[str, int] = {}
        for c in all_cands:
            by_dim[c.dimension] = by_dim.get(c.dimension, 0) + 1

        return OptimizationPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:10]}",
            workflow_id=graph.workflow_id,
            provider_mode=provider,
            baseline_stats=stats,
            candidates=all_cands,
            pareto_candidate_ids=pareto_ids,
            conflicts=conflicts,
            estimated_total_monthly_savings_usd=monthly_sav,
            context_audit=ctx_report.model_dump(),
            summary={
                "total_candidates": len(all_cands),
                "non_conflicting_candidates": len(non_conflicting),
                "pareto_frontier_count": len(pareto_ids),
                "counts_by_dimension": by_dim,
                "estimated_savings_usd_per_1k_runs": round(sav_1k_total, 4),
                "assumed_monthly_run_volume": monthly_run_volume,
            },
        )
