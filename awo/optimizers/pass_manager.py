"""
4-Tier Multi-Level IR Optimizing Compiler (`AWOPassManager`, `<= 340L`).
Composes all 7 AWO engines in research-backed hierarchical order:
Tier 1 (Lossless Canonicalize Fixpoint: Handoff -> Context Bloat -> Prune/Rules) ->
Tier 2 (Structural Pareto Fork: Cost-First Consolidation vs Latency-First Parallel) ->
Tier 3 (Execution Lowering: Model Routing -> Prompt Opt -> Bounded Shrink Recheck) ->
Tier 4 (Terminal KV-Cache Layout) + Exact Zero-Double-Count Branch Selection.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from awo.ir.models import ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.caching import analyze_caching_opportunities
from awo.optimizers.context_bloat import analyze_context_bloat
from awo.optimizers.handoff import analyze_data_handoffs
from awo.optimizers.model_routing import analyze_model_routing
from awo.optimizers.parallelization import analyze_parallelization, analyze_parallelization_async
from awo.optimizers.pass_models import (
    BranchKind,
    CompiledBranchPlan,
    CompilerPipelineResult,
    WorkflowState,
    build_branch_plan,
    compute_state_cost_1k,
    compute_state_hash,
    compute_state_latency_ms,
    is_node_pinned,
    select_pareto_branches,
)
from awo.optimizers.pass_virtual import (
    apply_virtual_consolidation,
    apply_virtual_context_bloat,
    apply_virtual_handoff,
    apply_virtual_parallelization,
    apply_virtual_prune_and_rules,
)
from awo.optimizers.pass_virtual_lower import (
    apply_virtual_caching,
    apply_virtual_model_routing,
    apply_virtual_prompt_opt,
    collect_baseline_overlap_cands,
)
from awo.optimizers.prompt_economics import _infer_tier
from awo.optimizers.prompt_opt import (
    analyze_prompt_optimization,
    analyze_prompt_optimization_async,
    build_async_openrouter_reflect_fn,
    build_openrouter_reflect_fn,
)
from awo.optimizers.routing_models import CatalogSnapshot, RoutingAuditReport, RoutingPolicyConfig
from awo.optimizers.routing_tournament import ShadowRunnerCallable
from awo.optimizers.topology import analyze_topology
from awo.providers.base import BaseLLMProvider


def _dedupe_cands(cands: Sequence[OptimizationCandidate]) -> List[OptimizationCandidate]:
    out: List[OptimizationCandidate] = []
    seen: set[str] = set()
    for c in cands:
        if c.candidate_id not in seen:
            seen.add(c.candidate_id)
            out.append(c)
    return out


class AWOPassManager:
    """Hierarchical 4-Tier IR Compiler eliminating cross-engine phase-ordering interference."""

    @staticmethod
    def _init_state(graph: WorkflowGraph, stats: WorkflowStats, traces: List[ExecutionTrace], causal_pins: Optional[Sequence[str]]) -> WorkflowState:
        st = WorkflowState(
            graph=graph.model_copy(deep=True),
            stats=stats.model_copy(deep=True),
            traces=list(traces),
            causal_pins=list(dict.fromkeys(str(p) for p in (causal_pins or []) if p)),
            effective_prompt_tokens_by_node={
                nid: int(ns.mean_prompt_tokens)
                for nid, ns in stats.node_stats.items()
                if ns.mean_prompt_tokens > 0
            },
            effective_model_by_node={n.node_id: n.model.model_id for n in graph.nodes if n.model.model_id},
        )
        st.state_hash = compute_state_hash(st)
        return st

    @staticmethod
    def _run_tier1_canonicalize(
        state: WorkflowState,
        *,
        provider: str,
        llm_provider: Optional[BaseLLMProvider],
        use_llm_reasoning: bool,
        max_context_passes: int,
        max_tier1_passes: int = 2,
    ) -> Tuple[WorkflowState, List[OptimizationCandidate], List[OptimizationCandidate], Any, int]:
        cur = state
        collected: List[OptimizationCandidate] = []
        prefix_cands: List[OptimizationCandidate] = []
        ctx_report: Any = None
        passes_run = 0

        for p_idx in range(1, max(1, max_tier1_passes) + 1):
            passes_run = p_idx
            prev_hash = cur.state_hash

            h_cands = analyze_data_handoffs(cur.graph, cur.stats, cur.traces)
            h_active = [c for c in h_cands if not any(is_node_pinned(n, cur.causal_pins) for n in c.target_nodes)]
            collected.extend(h_active)
            cur = apply_virtual_handoff(cur, h_active)

            ctx_cands, c_rep = analyze_context_bloat(
                cur.graph, cur.stats, cur.traces, provider=provider,
                llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, max_passes=max_context_passes,
            )
            if ctx_report is None:
                ctx_report = c_rep
            shrink_c = [c for c in ctx_cands if (c.evidence or {}).get("subtype") != "ctx_prefix_sabotage"]
            pref_c = [c for c in ctx_cands if (c.evidence or {}).get("subtype") == "ctx_prefix_sabotage"]
            collected.extend(shrink_c)
            prefix_cands.extend(pref_c)
            cur = apply_virtual_context_bloat(cur, shrink_c, c_rep)

            pinned_exact = {n.node_id for n in cur.graph.nodes if is_node_pinned(n.node_id, cur.causal_pins)}
            prune_cands = analyze_topology(
                cur.graph, cur.stats, cur.traces,
                enable_pruning_and_rules=True, enable_consolidation=False, exclude_nodes=pinned_exact,
            )
            collected.extend(prune_cands)
            cur = apply_virtual_prune_and_rules(cur, prune_cands)

            if cur.state_hash == prev_hash:
                break

        return cur, _dedupe_cands(collected), _dedupe_cands(prefix_cands), ctx_report, passes_run

    @staticmethod
    def _assemble_tier2_branches(
        w1: WorkflowState,
        cost_cons_cands: List[OptimizationCandidate],
        cost_cons_plan: Any,
        cost_par_cands: List[OptimizationCandidate],
        cost_par_diag: Any,
        lat_par_cands: List[OptimizationCandidate],
        lat_par_diag: Any,
        lat_cons_cands: List[OptimizationCandidate],
        lat_cons_plan: Any,
    ) -> Tuple[List[Tuple[BranchKind, str, WorkflowState, List[OptimizationCandidate]]], Any, Any]:
        w2_cost = apply_virtual_consolidation(w1, [c for c in cost_cons_cands if (c.evidence or {}).get("subtype") == "dp_chain_consolidation"], cost_cons_plan)
        w2_cost = apply_virtual_parallelization(w2_cost, cost_par_cands)
        w2_cost.branch_id = "cost_optimal"

        w2_lat = apply_virtual_parallelization(w1, lat_par_cands)
        w2_lat = apply_virtual_consolidation(w2_lat, [c for c in lat_cons_cands if (c.evidence or {}).get("subtype") == "dp_chain_consolidation"], lat_cons_plan)
        w2_lat.branch_id = "latency_optimal"

        cost_cands = cost_cons_cands + cost_par_cands
        lat_cands = lat_par_cands + lat_cons_cands
        primary_cons = cost_cons_plan or lat_cons_plan
        primary_diag = lat_par_diag or cost_par_diag

        if w2_cost.state_hash == w2_lat.state_hash:
            w2_cost.branch_id = "balanced"
            return [("balanced", "Joint cost and latency optimization", w2_cost, cost_cands)], primary_cons, primary_diag
        return [
            ("cost_optimal", "Minimize total USD cost per 1k runs via consolidation", w2_cost, cost_cands),
            ("latency_optimal", "Minimize critical-path latency via wave parallelization", w2_lat, lat_cands),
        ], primary_cons, primary_diag

    @staticmethod
    def _tier3a_routing(
        state: WorkflowState,
        *,
        provider: str,
        catalog_snapshot: Optional[CatalogSnapshot],
        routing_policy: Optional[RoutingPolicyConfig],
        routing_db_path: Optional[Path],
        shadow_runner: Optional[ShadowRunnerCallable],
        llm_provider: Optional[BaseLLMProvider],
        use_llm_reasoning: bool,
    ) -> Tuple[WorkflowState, List[OptimizationCandidate], Optional[RoutingAuditReport]]:
        route_cands, route_audit = analyze_model_routing(
            state.graph, state.stats, state.traces, provider=provider,
            catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, db_path=routing_db_path,
            effective_prompt_tokens_by_node=state.effective_prompt_tokens_by_node,
            shadow_runner=shadow_runner, llm_provider=llm_provider if use_llm_reasoning else None,
            allow_live_fetch=False, allow_legacy_fallback=True, return_audit=True,
        )
        route_active = [c for c in route_cands if not any(p in state.causal_pins for nid in c.target_nodes for p in (nid, f"route:{nid}"))]
        w3a = apply_virtual_model_routing(state, route_active)
        return w3a, route_active, route_audit

    @staticmethod
    def _tier3_recheck_and_tier4(
        w3a: WorkflowState,
        w3b: WorkflowState,
        prompt_cands: List[OptimizationCandidate],
        *,
        provider: str,
        catalog_snapshot: Optional[CatalogSnapshot],
        routing_policy: Optional[RoutingPolicyConfig],
        routing_db_path: Optional[Path],
    ) -> Tuple[WorkflowState, List[OptimizationCandidate], bool]:
        extra_cands: List[OptimizationCandidate] = []
        rechecked = False
        shrunk_ids = [
            c.target_nodes[0] for c in prompt_cands
            if c.target_nodes
            and (c.evidence or {}).get("original_tokens", 0) > 0
            and ((c.evidence or {}).get("tokens_saved_per_call", 0) / max(1, (c.evidence or {}).get("original_tokens", 1))) >= 0.40
            and _infer_tier(w3b.effective_model_by_node.get(c.target_nodes[0], "")) != "light"
        ]
        if shrunk_ids:
            rc_re, _ = analyze_model_routing(
                w3b.graph, w3b.stats, w3b.traces, provider=provider,
                catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, db_path=routing_db_path,
                effective_prompt_tokens_by_node=w3b.effective_prompt_tokens_by_node,
                allow_live_fetch=False, allow_legacy_fallback=True, return_audit=True,
            )
            sub_re = [c for c in rc_re if c.target_nodes and c.target_nodes[0] in shrunk_ids and c.estimated_savings_usd_per_1k_runs > 0]
            if sub_re:
                rechecked = True
                extra_cands.extend(sub_re)
                w3b = apply_virtual_model_routing(w3b, sub_re)

        cache_cands = analyze_caching_opportunities(w3b.graph, w3b.stats, w3b.traces, provider=provider)
        cache_active = [c for c in cache_cands if not any(is_node_pinned(n, w3b.causal_pins) for n in c.target_nodes)]
        w4 = apply_virtual_caching(w3b, cache_active)
        return w4, [*extra_cands, *cache_active], rechecked

    @staticmethod
    def _tier2_prep(w1: WorkflowState, catalog_snapshot: Optional[CatalogSnapshot], llm_provider: Optional[BaseLLMProvider], use_llm_reasoning: bool) -> Tuple[set[str], List[OptimizationCandidate], Any, WorkflowState]:
        pin_ex = {n.node_id for n in w1.graph.nodes if is_node_pinned(n.node_id, w1.causal_pins)}
        c_cons, p_cons = analyze_topology(w1.graph, w1.stats, w1.traces, catalog_snapshot=catalog_snapshot, llm_provider=llm_provider if use_llm_reasoning else None, enable_pruning_and_rules=False, enable_consolidation=True, exclude_nodes=pin_ex, return_plan=True)
        w_tmp_c = apply_virtual_consolidation(w1, [c for c in c_cons if (c.evidence or {}).get("subtype") == "dp_chain_consolidation"], p_cons)
        return pin_ex, c_cons, p_cons, w_tmp_c

    @staticmethod
    def _tier2_post_lat(w1: WorkflowState, l_par: List[OptimizationCandidate], pin_ex: set[str], catalog_snapshot: Optional[CatalogSnapshot], llm_provider: Optional[BaseLLMProvider], use_llm_reasoning: bool) -> Tuple[List[OptimizationCandidate], Any]:
        par_prot = {nid for c in l_par if len(c.target_nodes) >= 2 and c.estimated_savings_usd_per_1k_runs >= 0 for nid in c.target_nodes}
        w_tmp_l = apply_virtual_parallelization(w1, l_par)
        return analyze_topology(w_tmp_l.graph, w_tmp_l.stats, w_tmp_l.traces, catalog_snapshot=catalog_snapshot, llm_provider=llm_provider if use_llm_reasoning else None, enable_pruning_and_rules=False, enable_consolidation=True, exclude_nodes=pin_ex | par_prot, return_plan=True)

    @staticmethod
    def _assemble_result(
        w0: WorkflowState, w1: WorkflowState, branches: List[CompiledBranchPlan], start_tier: str, objective: str,
        t1_passes: int, recheck_any: bool, provider: str, catalog_snapshot: Optional[CatalogSnapshot],
        ctx_report: Any, par_diag: Any, route_audit: Optional[RoutingAuditReport], cons_plan: Any,
    ) -> CompilerPipelineResult:
        sel_id, p_ids = select_pareto_branches(branches, objective)
        sel_b = next((b for b in branches if b.branch_id == sel_id), branches[0])
        base_cands = [c for b in branches for c in b.candidates] if len(branches) > 1 else list(sel_b.candidates)
        surviving = {n.get("node_id") for n in sel_b.final_graph.get("nodes", []) if n.get("node_id")}
        merged_all = (
            collect_baseline_overlap_cands(w0, _dedupe_cands(base_cands), surviving, provider=provider, catalog_snapshot=catalog_snapshot)
            if start_tier == "canonicalize" else _dedupe_cands(sel_b.candidates)
        )
        return CompilerPipelineResult(
            branches=branches, selected_branch_id=sel_id, pareto_branch_ids=p_ids, tier1_fixpoint_passes=max(1, t1_passes),
            tier3_recheck_triggered=recheck_any, causal_pins=sorted(set(w1.causal_pins)), baseline_cost_1k_usd=compute_state_cost_1k(w0.graph, w0.stats),
            baseline_latency_ms=compute_state_latency_ms(w0.graph, w0.stats), all_discovered_candidates=merged_all,
            context_audit=ctx_report.model_dump() if ctx_report is not None else None, parallel_diagnostics=par_diag.model_dump() if par_diag is not None else None,
            routing_audit=route_audit.model_dump() if route_audit is not None else None, consolidation_plan=cons_plan.model_dump() if cons_plan is not None else None,
        )

    def compile(
        self, graph: WorkflowGraph, stats: WorkflowStats, traces: Optional[List[ExecutionTrace]] = None, *,
        provider: str = "openrouter", start_tier: str = "canonicalize", objective: str = "balanced",
        causal_pins: Optional[Sequence[str]] = None, llm_provider: Optional[BaseLLMProvider] = None,
        use_llm_reasoning: bool = True, max_context_passes: int = 3, catalog_snapshot: Optional[CatalogSnapshot] = None,
        routing_policy: Optional[RoutingPolicyConfig] = None, routing_db_path: Optional[Path] = None,
        shadow_runner: Optional[ShadowRunnerCallable] = None, reflect_fn: Optional[Callable[..., str]] = None,
        prompt_eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    ) -> CompilerPipelineResult:
        """Synchronously execute the 4-Tier Multi-Level IR compiler pipeline."""
        w0 = self._init_state(graph, stats, list(traces or []), causal_pins)
        w1, t1_cands, pref_cands, ctx_report, t1_passes = (
            self._run_tier1_canonicalize(w0, provider=provider, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, max_context_passes=max_context_passes)
            if start_tier == "canonicalize" else (w0, [], [], None, 0)
        )
        cons_plan, par_diag = None, None
        if start_tier in ("canonicalize", "topology"):
            pin_ex, c_cons, p_cons, w_tmp_c = self._tier2_prep(w1, catalog_snapshot, llm_provider, use_llm_reasoning)
            c_par, d_cpar = analyze_parallelization(w_tmp_c.graph, w_tmp_c.stats, w_tmp_c.traces, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, return_diagnostics=True, catalog_snapshot=catalog_snapshot)
            l_par, d_lpar = analyze_parallelization(w1.graph, w1.stats, w1.traces, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, return_diagnostics=True, catalog_snapshot=catalog_snapshot)
            l_cons, lp_cons = self._tier2_post_lat(w1, l_par, pin_ex, catalog_snapshot, llm_provider, use_llm_reasoning)
            forks, cons_plan, par_diag = self._assemble_tier2_branches(w1, c_cons, p_cons, c_par, d_cpar, l_par, d_lpar, l_cons, lp_cons)
        else:
            forks = [("balanced", "Post-Wave-1 Lowering & KV Layout", w1, [])]

        eff_reflect = reflect_fn or (build_openrouter_reflect_fn(llm_provider, db_path=routing_db_path) if (llm_provider is not None and use_llm_reasoning) else None)
        branches, route_audit, recheck_any = [], None, False
        for b_id, b_obj, b_state, b_t2 in forks:
            w3a, r_c, r_aud = self._tier3a_routing(b_state, provider=provider, catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, routing_db_path=routing_db_path, shadow_runner=shadow_runner, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning)
            route_audit = route_audit or r_aud
            p_c = analyze_prompt_optimization(w3a.graph, w3a.stats, w3a.traces, reflect_fn=eff_reflect, eval_fn=prompt_eval_fn, effective_prompt_tokens_by_node=w3a.effective_prompt_tokens_by_node, catalog_snapshot=catalog_snapshot, pinned_block_ids=w3a.causal_pins, effective_model_by_node=w3a.effective_model_by_node)
            w3b = apply_virtual_prompt_opt(w3a, p_c)
            w4, tail_c, rchk = self._tier3_recheck_and_tier4(w3a, w3b, p_c, provider=provider, catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, routing_db_path=routing_db_path)
            recheck_any = recheck_any or rchk
            branches.append(build_branch_plan(b_id, b_obj, w0, w4, [*t1_cands, *b_t2, *r_c, *p_c, *tail_c, *pref_cands], fixpoint_converged=(t1_passes <= 2)))
        return self._assemble_result(w0, w1, branches, start_tier, objective, t1_passes, recheck_any, provider, catalog_snapshot, ctx_report, par_diag, route_audit, cons_plan)

    async def compile_async(
        self, graph: WorkflowGraph, stats: WorkflowStats, traces: Optional[List[ExecutionTrace]] = None, *,
        provider: str = "openrouter", start_tier: str = "canonicalize", objective: str = "balanced",
        causal_pins: Optional[Sequence[str]] = None, llm_provider: Optional[BaseLLMProvider] = None,
        use_llm_reasoning: bool = True, max_context_passes: int = 3, catalog_snapshot: Optional[CatalogSnapshot] = None,
        routing_policy: Optional[RoutingPolicyConfig] = None, routing_db_path: Optional[Path] = None,
        shadow_runner: Optional[ShadowRunnerCallable] = None, reflect_fn: Optional[Callable[..., Any]] = None,
        prompt_eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    ) -> CompilerPipelineResult:
        """Async 4-Tier compiler executing parallelization and GEPA reflection natively on ASGI loops."""
        w0 = self._init_state(graph, stats, list(traces or []), causal_pins)
        w1, t1_cands, pref_cands, ctx_report, t1_passes = (
            self._run_tier1_canonicalize(w0, provider=provider, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, max_context_passes=max_context_passes)
            if start_tier == "canonicalize" else (w0, [], [], None, 0)
        )
        cons_plan, par_diag = None, None
        if start_tier in ("canonicalize", "topology"):
            pin_ex, c_cons, p_cons, w_tmp_c = self._tier2_prep(w1, catalog_snapshot, llm_provider, use_llm_reasoning)
            c_par, d_cpar = await analyze_parallelization_async(w_tmp_c.graph, w_tmp_c.stats, w_tmp_c.traces, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, return_diagnostics=True, catalog_snapshot=catalog_snapshot)
            l_par, d_lpar = await analyze_parallelization_async(w1.graph, w1.stats, w1.traces, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning, return_diagnostics=True, catalog_snapshot=catalog_snapshot)
            l_cons, lp_cons = self._tier2_post_lat(w1, l_par, pin_ex, catalog_snapshot, llm_provider, use_llm_reasoning)
            forks, cons_plan, par_diag = self._assemble_tier2_branches(w1, c_cons, p_cons, c_par, d_cpar, l_par, d_lpar, l_cons, lp_cons)
        else:
            forks = [("balanced", "Post-Wave-1 Lowering & KV Layout", w1, [])]

        eff_reflect = reflect_fn or (build_async_openrouter_reflect_fn(llm_provider, db_path=routing_db_path) if (llm_provider is not None and use_llm_reasoning) else None)
        branches, route_audit, recheck_any = [], None, False
        for b_id, b_obj, b_state, b_t2 in forks:
            w3a, r_c, r_aud = self._tier3a_routing(b_state, provider=provider, catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, routing_db_path=routing_db_path, shadow_runner=shadow_runner, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning)
            route_audit = route_audit or r_aud
            p_c = await analyze_prompt_optimization_async(w3a.graph, w3a.stats, w3a.traces, reflect_fn=eff_reflect, eval_fn=prompt_eval_fn, effective_prompt_tokens_by_node=w3a.effective_prompt_tokens_by_node, catalog_snapshot=catalog_snapshot, pinned_block_ids=w3a.causal_pins, effective_model_by_node=w3a.effective_model_by_node)
            w3b = apply_virtual_prompt_opt(w3a, p_c)
            w4, tail_c, rchk = self._tier3_recheck_and_tier4(w3a, w3b, p_c, provider=provider, catalog_snapshot=catalog_snapshot, routing_policy=routing_policy, routing_db_path=routing_db_path)
            recheck_any = recheck_any or rchk
            branches.append(build_branch_plan(b_id, b_obj, w0, w4, [*t1_cands, *b_t2, *r_c, *p_c, *tail_c, *pref_cands], fixpoint_converged=(t1_passes <= 2)))
        return self._assemble_result(w0, w1, branches, start_tier, objective, t1_passes, recheck_any, provider, catalog_snapshot, ctx_report, par_diag, route_audit, cons_plan)
