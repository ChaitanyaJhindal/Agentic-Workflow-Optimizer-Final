"""
Cross-Engine Optimization Orchestrator (`<= 350L`):
Executes engines in causal order (Structural/Context Bloat FIRST -> Post-Bloat Model Routing
SECOND -> Parallelism & Caching), resolves conflicts, prevents USD double-counting,
extracts Pareto Frontier, and builds an ROI-ranked OptimizationPlan.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple
import uuid

from awo.ir.models import ExecutionTrace, OptimizationCandidate, OptimizationPlan, WorkflowGraph, WorkflowStats
from awo.optimizers.caching import analyze_caching_opportunities
from awo.optimizers.context_bloat import analyze_context_bloat
from awo.optimizers.handoff import analyze_data_handoffs
from awo.optimizers.model_routing import analyze_model_routing
from awo.optimizers.parallelization import analyze_parallelization, analyze_parallelization_async
from awo.optimizers.prompt_opt import (
    analyze_prompt_optimization,
    analyze_prompt_optimization_async,
    build_async_openrouter_reflect_fn,
    build_openrouter_reflect_fn,
)
from awo.optimizers.routing_models import CatalogSnapshot, RoutingAuditReport, RoutingPolicyConfig
from awo.optimizers.routing_tournament import ShadowRunnerCallable
from awo.optimizers.topology import analyze_topology
from awo.providers.base import BaseLLMProvider, estimate_cost_usd


def detect_plan_conflicts(candidates: List[OptimizationCandidate]) -> List[Dict[str, Any]]:
    """Detect incompatible optimizations targeting the same node."""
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
                    _link(eliminated_nodes[nid], c.candidate_id, f"Node '{nid}' compiled/pruned by '{eliminated_nodes[nid]}' cannot also receive '{c.candidate_id}'.", "eliminated_node_conflict")
        if sub != "dp_chain_consolidation" and (
            c.dimension in ("model_routing", "parallelization", "data_handoff", "context_bloat", "prompt_optimization", "caching")
            or str(sub or "").startswith("agentprune_")
        ):
            seen_cons: set[str] = set()
            for nid in c.target_nodes:
                if nid in consolidated_nodes:
                    cons_id = consolidated_nodes[nid]
                    if cons_id not in seen_cons:
                        seen_cons.add(cons_id)
                        _link(cons_id, c.candidate_id, f"Node '{nid}' consolidated by '{cons_id}' conflicts with '{c.candidate_id}'.", "consolidation_overlap")

    by_id = {c.candidate_id: c for c in candidates}
    for cc in [c for c in candidates if c.dimension == "context_bloat"]:
        csub = (cc.evidence or {}).get("subtype")
        for nid in cc.target_nodes:
            if csub == "ctx_prefix_sabotage" and f"cache_prefix_{nid}" in by_id:
                _link(cc.candidate_id, f"cache_prefix_{nid}", f"Empirical prefix analysis supersedes static prefix heuristic on '{nid}'.", "prefix_overlap")
            if csub in ("ctx_rule_dedup", "ctx_branch_scope", "ctx_prefix_sabotage") and f"prompt_opt_{nid}" in by_id:
                _link(cc.candidate_id, f"prompt_opt_{nid}", f"Rule/branch/prefix context rewrite overlaps prompt optimization on '{nid}'.", "prompt_overlap")
            if csub in ("ctx_dead_context", "ctx_turn_masking"):
                overlap_fields = set((cc.evidence or {}).get("overlapping_fields") or [])
                if f"handoff_artifact_{nid}" in by_id:
                    _link(cc.candidate_id, f"handoff_artifact_{nid}", f"Dead/masked payload overlaps artifact offload on '{nid}'.", "handoff_overlap")
                for hc in candidates:
                    if hc.candidate_id.startswith("handoff_proj_") and nid in hc.target_nodes:
                        if overlap_fields & set((hc.evidence or {}).get("pruned_fields") or []):
                            _link(cc.candidate_id, hc.candidate_id, f"Dead context overlaps handoff projection on '{nid}'.", "handoff_field_overlap")

    for pc in [c for c in candidates if c.dimension == "prompt_optimization"]:
        for nid in pc.target_nodes:
            if f"cache_prefix_{nid}" in by_id:
                _link(f"cache_prefix_{nid}", pc.candidate_id, f"Prefix rewrite and prompt rewrite modify the same prompt string on '{nid}'.", "prompt_prefix_overlap")

    for ap in [c for c in candidates if (c.evidence or {}).get("subtype") == "agentprune_spatial_edge"]:
        pe = (ap.evidence or {}).get("pruned_edge") or {}
        src_n, dst_n = pe.get("source"), pe.get("target")
        if src_n and dst_n:
            for suffix_id in (f"handoff_proj_{src_n}_to_{dst_n}", f"handoff_nested_{src_n}_to_{dst_n}"):
                if suffix_id in by_id:
                    _link(ap.candidate_id, suffix_id, f"Pruning edge '{src_n}'->'{dst_n}' supersedes field projection.", "edge_prune_handoff_overlap")

    for hc in [c for c in candidates if (c.evidence or {}).get("subtype") == "jsonpath_nested_project"]:
        prod_n = (hc.evidence or {}).get("producer")
        art_c = by_id.get(f"handoff_artifact_{prod_n}") if prod_n else None
        if art_c is not None:
            off_roots = {f.split(".")[0] for f in ((art_c.evidence or {}).get("active_consumer_fields") or [])}
            prn_roots = {str(p).split(".")[1].split("[*]")[0] for p in ((hc.evidence or {}).get("pruned_jsonpaths") or []) if "." in str(p)}
            if off_roots & prn_roots or not off_roots:
                _link(art_c.candidate_id, hc.candidate_id, f"Artifact offload on '{prod_n}' overlaps nested projection.", "artifact_nested_overlap")

    spec_targets: Dict[str, List[str]] = {}
    wave_node_sets: List[Tuple[str, set[str]]] = []
    for c in candidates:
        sub = (c.evidence or {}).get("subtype")
        if sub == "speculative_readonly_overlap":
            spec_targets[c.candidate_id] = list(c.target_nodes)
        elif c.dimension == "parallelization" and len(c.target_nodes) >= 2:
            wave_node_sets.append((c.candidate_id, set(c.target_nodes)))
    for scid, stgts in spec_targets.items():
        if len(stgts) >= 2:
            for wcid, wset in wave_node_sets:
                if set(stgts) <= wset:
                    _link(wcid, scid, f"Unconditional wave '{wcid}' supersedes speculative overlap '{scid}'.", "speculative_wave_overlap")
    return conflicts


def select_pareto_candidates(candidates: List[OptimizationCandidate]) -> List[str]:
    """Compute non-dominated Pareto frontier over (savings_usd_1k, latency_reduction_pct, risk_rank)."""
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
            no_worse = b.estimated_savings_usd_per_1k_runs >= a.estimated_savings_usd_per_1k_runs and b.estimated_latency_reduction_pct >= a.estimated_latency_reduction_pct and rb <= ra
            strictly_better = b.estimated_savings_usd_per_1k_runs > a.estimated_savings_usd_per_1k_runs or b.estimated_latency_reduction_pct > a.estimated_latency_reduction_pct or rb < ra
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            frontier.append(a.candidate_id)
    return frontier


def _node_baseline_cost_1k(graph: WorkflowGraph, stats: WorkflowStats) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for n in graph.nodes:
        ns = stats.node_stats.get(n.node_id)
        if ns and ns.mean_cost_usd > 0:
            out[n.node_id] = ns.mean_cost_usd * 1000.0
        else:
            pt = int(ns.mean_prompt_tokens) if ns and ns.mean_prompt_tokens > 0 else max(300, n.prompt.estimated_prompt_tokens or 300)
            ct = int(ns.mean_completion_tokens) if ns and ns.mean_completion_tokens > 0 else 150
            out[n.node_id] = estimate_cost_usd(n.model.model_id or "openai/gpt-oss-120b", pt, ct) * 1000.0
    return out


class OptimizationOrchestrator:
    """Runs all 7 AWO optimization engines in causal order and synthesizes a non-dominated ROI plan."""

    @staticmethod
    def _run_stage_one(
        graph: WorkflowGraph, stats: WorkflowStats, tr_list: List[ExecutionTrace], *,
        provider: str, reflect_fn: Optional[Callable[[str, str], str]], llm_provider: Optional[BaseLLMProvider],
        use_llm_reasoning: bool, max_context_passes: int, catalog_snapshot: Optional[CatalogSnapshot],
        routing_policy: Optional[RoutingPolicyConfig], routing_db_path: Optional[Path], shadow_runner: Optional[ShadowRunnerCallable],
        prompt_eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    ) -> Tuple[List[OptimizationCandidate], Any, RoutingAuditReport]:
        ctx_cands, ctx_report = analyze_context_bloat(
            graph, stats, tr_list, provider=provider, llm_provider=llm_provider,
            use_llm_reasoning=use_llm_reasoning, max_passes=max_context_passes,
        )
        eff_prompt_by_node = {
            bk.node_id: max(128, bk.total_tokens - bk.estimated_waste_tokens)
            for bk in ctx_report.bucket_table if bk.total_tokens > 0
        }
        route_cands, route_audit = analyze_model_routing(
            graph, stats, tr_list, provider=provider, catalog_snapshot=catalog_snapshot,
            routing_policy=routing_policy, db_path=routing_db_path, effective_prompt_tokens_by_node=eff_prompt_by_node,
            shadow_runner=shadow_runner, llm_provider=llm_provider if use_llm_reasoning else None,
            allow_live_fetch=False, allow_legacy_fallback=True, return_audit=True,
        )
        eff_reflect = reflect_fn or (build_openrouter_reflect_fn(llm_provider, db_path=routing_db_path) if (llm_provider is not None and use_llm_reasoning) else None)
        pins = [p.block_id for p in ctx_report.causal_pin_ledger]
        routed_m = {c.target_nodes[0]: str(c.codemod_specs[0].get("to_model") or "") for c in route_cands if c.target_nodes and c.codemod_specs and c.codemod_specs[0].get("to_model")}
        all_cands: List[OptimizationCandidate] = []
        all_cands.extend(analyze_caching_opportunities(graph, stats, tr_list, provider=provider))
        all_cands.extend(route_cands)
        all_cands.extend(analyze_prompt_optimization(graph, stats, tr_list, reflect_fn=eff_reflect, eval_fn=prompt_eval_fn, effective_prompt_tokens_by_node=eff_prompt_by_node, catalog_snapshot=catalog_snapshot, pinned_block_ids=pins, effective_model_by_node=routed_m))
        topo_cands, cons_plan = analyze_topology(
            graph,
            stats,
            tr_list,
            catalog_snapshot=catalog_snapshot,
            llm_provider=llm_provider if use_llm_reasoning else None,
            return_plan=True,
        )
        all_cands.extend(topo_cands)
        all_cands.extend(analyze_data_handoffs(graph, stats, tr_list))
        all_cands.extend(ctx_cands)
        return all_cands, ctx_report, route_audit, cons_plan  # type: ignore[return-value]

    @staticmethod
    def _assemble_plan(
        graph: WorkflowGraph, stats: WorkflowStats, all_cands: List[OptimizationCandidate], *,
        provider: str, monthly_run_volume: int, ctx_report: Any, parallel_diag: Any = None,
        route_audit: Optional[RoutingAuditReport] = None, cons_plan: Any = None,
    ) -> OptimizationPlan:
        conflicts = detect_plan_conflicts(all_cands)
        _score = lambda c: (-round(round(c.estimated_savings_usd_per_1k_runs * 100.0 + c.estimated_latency_reduction_pct * 0.5, 4) * c.confidence, 6), c.candidate_id)
        speculative = [c for c in all_cands if c.estimated_savings_usd_per_1k_runs < 0 or (c.evidence or {}).get("subtype") == "speculative_readonly_overlap"]
        cost_safe = sorted([c for c in all_cands if c not in speculative], key=_score)
        speculative.sort(key=lambda c: (-round(c.estimated_latency_reduction_pct * c.confidence, 6), c.candidate_id))
        all_cands[:] = [*cost_safe, *speculative]

        blocked_ids: set[str] = set()
        non_conflicting: List[OptimizationCandidate] = []
        for c in cost_safe:
            if c.candidate_id not in blocked_ids:
                blocked_ids.update(c.conflicts_with)
                non_conflicting.append(c)

        non_conf_spec: List[OptimizationCandidate] = []
        for c in speculative:
            if c.candidate_id not in blocked_ids:
                blocked_ids.update(c.conflicts_with)
                non_conf_spec.append(c)

        pareto_ids = select_pareto_candidates(non_conflicting + non_conf_spec)
        spec_pareto_ids = [c.candidate_id for c in non_conf_spec if c.candidate_id in set(pareto_ids)]

        rem_node_budget = _node_baseline_cost_1k(graph, stats)
        sav_1k_total = 0.0
        for c in non_conflicting:
            raw_s = max(0.0, c.estimated_savings_usd_per_1k_runs)
            tgts = [n for n in c.target_nodes if n in rem_node_budget]
            if not tgts:
                sav_1k_total += raw_s
                continue
            avail = sum(max(0.0, rem_node_budget[n]) for n in tgts)
            capped = min(raw_s, avail)
            sav_1k_total += capped
            if avail > 0:
                ratio = capped / avail
                for n in tgts:
                    rem_node_budget[n] = max(0.0, rem_node_budget[n] * (1.0 - ratio))
        monthly_sav = round(sav_1k_total * (monthly_run_volume / 1000.0), 2)

        by_dim: Dict[str, int] = {}
        for c in all_cands:
            by_dim[c.dimension] = by_dim.get(c.dimension, 0) + 1

        return OptimizationPlan(
            plan_id=f"plan_{uuid.uuid4().hex[:10]}", workflow_id=graph.workflow_id, provider_mode=provider,
            baseline_stats=stats, candidates=all_cands, pareto_candidate_ids=pareto_ids, conflicts=conflicts,
            estimated_total_monthly_savings_usd=monthly_sav, context_audit=ctx_report.model_dump(),
            parallel_diagnostics=parallel_diag.model_dump() if parallel_diag is not None else None,
            routing_audit=route_audit.model_dump() if route_audit is not None else None,
            consolidation_plan=cons_plan.model_dump() if cons_plan is not None else None,
            summary={
                "total_candidates": len(all_cands),
                "non_conflicting_candidates": len(non_conflicting),
                "pareto_frontier_count": len(pareto_ids),
                "speculative_pareto_candidate_ids": spec_pareto_ids,
                "counts_by_dimension": by_dim,
                "estimated_savings_usd_per_1k_runs": round(sav_1k_total, 4),
                "assumed_monthly_run_volume": monthly_run_volume,
                "routing_catalog_hash": route_audit.catalog_hash if route_audit is not None else "",
                "routing_policy_hash": route_audit.policy_hash if route_audit is not None else "",
                "consolidation_status": cons_plan.status if cons_plan is not None else "already_optimal",
            },
        )

    def build_plan(
        self, graph: WorkflowGraph, stats: WorkflowStats, traces: Optional[List[ExecutionTrace]] = None, *,
        provider: str = "groq", monthly_run_volume: int = 100_000, reflect_fn: Optional[Callable[[str, str], str]] = None,
        llm_provider: Optional[BaseLLMProvider] = None, use_llm_reasoning: bool = True, max_context_passes: int = 3,
        catalog_snapshot: Optional[CatalogSnapshot] = None, routing_policy: Optional[RoutingPolicyConfig] = None,
        routing_db_path: Optional[Path] = None, shadow_runner: Optional[ShadowRunnerCallable] = None,
        prompt_eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    ) -> OptimizationPlan:
        tr_list = list(traces or [])
        all_cands, ctx_report, route_audit, cons_plan = self._run_stage_one(
            graph, stats, tr_list, provider=provider, reflect_fn=reflect_fn, llm_provider=llm_provider,
            use_llm_reasoning=use_llm_reasoning, max_context_passes=max_context_passes,
            catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, routing_db_path=routing_db_path, shadow_runner=shadow_runner, prompt_eval_fn=prompt_eval_fn,
        )
        par_cands, par_diag = analyze_parallelization(
            graph, stats, tr_list, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning,
            return_diagnostics=True, catalog_snapshot=catalog_snapshot,
        )
        all_cands.extend(par_cands)
        return self._assemble_plan(graph, stats, all_cands, provider=provider, monthly_run_volume=monthly_run_volume, ctx_report=ctx_report, parallel_diag=par_diag, route_audit=route_audit, cons_plan=cons_plan)

    @staticmethod
    async def _run_stage_one_async(
        graph: WorkflowGraph, stats: WorkflowStats, tr_list: List[ExecutionTrace], *,
        provider: str, reflect_fn: Optional[Callable[..., Any]], llm_provider: Optional[BaseLLMProvider],
        use_llm_reasoning: bool, max_context_passes: int, catalog_snapshot: Optional[CatalogSnapshot],
        routing_policy: Optional[RoutingPolicyConfig], routing_db_path: Optional[Path], shadow_runner: Optional[ShadowRunnerCallable],
        prompt_eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    ) -> Tuple[List[OptimizationCandidate], Any, RoutingAuditReport, Any]:
        ctx_cands, ctx_report = analyze_context_bloat(graph, stats, tr_list, provider=provider, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, max_passes=max_context_passes)
        eff_prompt_by_node = {bk.node_id: max(128, bk.total_tokens - bk.estimated_waste_tokens) for bk in ctx_report.bucket_table if bk.total_tokens > 0}
        route_cands, route_audit = analyze_model_routing(graph, stats, tr_list, provider=provider, catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, db_path=routing_db_path, effective_prompt_tokens_by_node=eff_prompt_by_node, shadow_runner=shadow_runner, llm_provider=llm_provider if use_llm_reasoning else None, allow_live_fetch=False, allow_legacy_fallback=True, return_audit=True)
        eff_reflect = reflect_fn or (build_async_openrouter_reflect_fn(llm_provider, db_path=routing_db_path) if (llm_provider is not None and use_llm_reasoning) else None)
        pins = [p.block_id for p in ctx_report.causal_pin_ledger]
        routed_m = {c.target_nodes[0]: str(c.codemod_specs[0].get("to_model") or "") for c in route_cands if c.target_nodes and c.codemod_specs and c.codemod_specs[0].get("to_model")}
        all_cands: List[OptimizationCandidate] = []
        all_cands.extend(analyze_caching_opportunities(graph, stats, tr_list, provider=provider))
        all_cands.extend(route_cands)
        all_cands.extend(await analyze_prompt_optimization_async(graph, stats, tr_list, reflect_fn=eff_reflect, eval_fn=prompt_eval_fn, effective_prompt_tokens_by_node=eff_prompt_by_node, catalog_snapshot=catalog_snapshot, pinned_block_ids=pins, effective_model_by_node=routed_m))
        topo_cands, cons_plan = analyze_topology(graph, stats, tr_list, catalog_snapshot=catalog_snapshot, llm_provider=llm_provider if use_llm_reasoning else None, return_plan=True)
        all_cands.extend(topo_cands)
        all_cands.extend(analyze_data_handoffs(graph, stats, tr_list))
        all_cands.extend(ctx_cands)
        return all_cands, ctx_report, route_audit, cons_plan

    async def build_plan_async(
        self, graph: WorkflowGraph, stats: WorkflowStats, traces: Optional[List[ExecutionTrace]] = None, *,
        provider: str = "groq", monthly_run_volume: int = 100_000, reflect_fn: Optional[Callable[[str, str], str]] = None,
        llm_provider: Optional[BaseLLMProvider] = None, use_llm_reasoning: bool = True, max_context_passes: int = 3,
        catalog_snapshot: Optional[CatalogSnapshot] = None, routing_policy: Optional[RoutingPolicyConfig] = None,
        routing_db_path: Optional[Path] = None, shadow_runner: Optional[ShadowRunnerCallable] = None,
        prompt_eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    ) -> OptimizationPlan:
        """Async coordinator running Engine 3 & 4 natively on an active ASGI event loop."""
        tr_list = list(traces or [])
        all_cands, ctx_report, route_audit, cons_plan = await self._run_stage_one_async(
            graph, stats, tr_list, provider=provider, reflect_fn=reflect_fn, llm_provider=llm_provider,
            use_llm_reasoning=use_llm_reasoning, max_context_passes=max_context_passes,
            catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, routing_db_path=routing_db_path, shadow_runner=shadow_runner, prompt_eval_fn=prompt_eval_fn,
        )
        par_cands, par_diag = await analyze_parallelization_async(
            graph, stats, tr_list, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning,
            return_diagnostics=True, catalog_snapshot=catalog_snapshot,
        )
        all_cands.extend(par_cands)
        return self._assemble_plan(graph, stats, all_cands, provider=provider, monthly_run_volume=monthly_run_volume, ctx_report=ctx_report, parallel_diag=par_diag, route_audit=route_audit, cons_plan=cons_plan)
