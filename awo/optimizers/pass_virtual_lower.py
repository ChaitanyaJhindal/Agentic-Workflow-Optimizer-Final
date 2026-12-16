"""
Lower-Tier (Tier 3 & 4) Virtual IR State Transformers & MCP Wave Dispatcher (`<= 175L`).
Split cleanly from `pass_virtual.py` so every AWO file stays `<= 350` lines.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence, Set

from awo.ir.models import AgentNode, NodeTelemetryStats, OptimizationCandidate
from awo.optimizers.caching import analyze_caching_opportunities
from awo.optimizers.model_routing import analyze_model_routing
from awo.optimizers.prompt_opt import analyze_prompt_optimization
from awo.optimizers.pass_models import (
    AppliedPassStep,
    PassTier,
    WorkflowState,
    compute_state_cost_1k,
    compute_state_hash,
    compute_state_latency_ms,
    compute_state_tokens,
    is_node_pinned,
)


def clone_state(state: WorkflowState) -> WorkflowState:
    return state.model_copy(deep=True)


def ensure_node_stat(state: WorkflowState, node: AgentNode) -> NodeTelemetryStats:
    ns = state.stats.node_stats.get(node.node_id)
    if ns is None:
        pt = float(max(120, node.prompt.estimated_prompt_tokens or 150))
        ns = NodeTelemetryStats(
            node_id=node.node_id,
            call_count=max(1, state.stats.trace_count or 1),
            mean_prompt_tokens=pt,
            mean_completion_tokens=80.0,
            mean_total_tokens=pt + 80.0,
            mean_cost_usd=0.0,
            mean_latency_ms=max(120.0, pt * 0.15 + 640.0),
        )
        state.stats.node_stats[node.node_id] = ns
    return ns


def record_step(
    before: WorkflowState,
    after: WorkflowState,
    *,
    tier: PassTier,
    pass_name: str,
    cands: Sequence[OptimizationCandidate],
    invalidated: Sequence[str],
) -> WorkflowState:
    cb = compute_state_cost_1k(before.graph, before.stats)
    ca = compute_state_cost_1k(after.graph, after.stats)
    lb = compute_state_latency_ms(before.graph, before.stats)
    la = compute_state_latency_ms(after.graph, after.stats)
    tb = compute_state_tokens(before.graph, before.stats)
    ta = compute_state_tokens(after.graph, after.stats)
    tgts: List[str] = []
    for c in cands:
        for n in c.target_nodes:
            if n not in tgts:
                tgts.append(n)
    after.invalidated_analyses = sorted(set(after.invalidated_analyses) | set(invalidated))
    after.lineage.append(
        AppliedPassStep(
            tier=tier,
            pass_name=pass_name,
            candidate_ids=[c.candidate_id for c in cands],
            target_nodes=tgts,
            cost_before_1k_usd=cb,
            cost_after_1k_usd=ca,
            incremental_savings_1k_usd=round(cb - ca, 6),
            latency_before_ms=lb,
            latency_after_ms=la,
            tokens_before=tb,
            tokens_after=ta,
            invalidated_analyses=list(invalidated),
        )
    )
    after.state_hash = compute_state_hash(after)
    return after


def apply_virtual_model_routing(state: WorkflowState, cands: Sequence[OptimizationCandidate]) -> WorkflowState:
    """Tier 3a (Engine 2): Update target models and reflect routed cost/latency onto IR."""
    if not cands:
        return state
    nxt = clone_state(state)
    nmap = nxt.graph.node_map()
    changed = False
    for c in cands:
        if any(is_node_pinned(n, nxt.causal_pins) for n in c.target_nodes):
            continue
        sp = next((s for s in c.codemod_specs if s.get("type") == "model_swap"), None)
        if not sp or not c.target_nodes:
            continue
        to_m = str(sp.get("to_model") or sp.get("canonical_slug") or "")
        nid = c.target_nodes[0]
        node = nmap.get(nid)
        if not to_m or node is None:
            continue
        node.model.model_id = to_m
        nxt.effective_model_by_node[nid] = to_m
        ns = ensure_node_stat(nxt, node)
        if c.estimated_savings_usd_per_1k_runs > 0 and ns.mean_cost_usd > 0:
            ns.mean_cost_usd = max(0.0, ns.mean_cost_usd - c.estimated_savings_usd_per_1k_runs / 1000.0)
        if c.estimated_latency_reduction_pct > 0 and ns.mean_latency_ms > 0:
            ns.mean_latency_ms = max(20.0, ns.mean_latency_ms * (1.0 - min(0.80, c.estimated_latency_reduction_pct / 100.0)))
        changed = True
    if not changed:
        return state
    return record_step(state, nxt, tier="lowering", pass_name="model_routing", cands=cands, invalidated=["models", "cost"])


def apply_virtual_prompt_opt(state: WorkflowState, cands: Sequence[OptimizationCandidate]) -> WorkflowState:
    """Tier 3b (Engine 4): Update rewritten prompt strings & KV-adjusted decode/prefill projections."""
    if not cands:
        return state
    nxt = clone_state(state)
    nmap = nxt.graph.node_map()
    changed = False
    for c in cands:
        if not c.target_nodes or is_node_pinned(c.target_nodes[0], nxt.causal_pins):
            continue
        nid = c.target_nodes[0]
        node = nmap.get(nid)
        sp = next((s for s in c.codemod_specs if s.get("type") == "prompt_rewrite"), None)
        if node is None or sp is None:
            continue
        opt_p = str(sp.get("optimized_prompt") or "")
        if opt_p:
            node.prompt.system_prompt = opt_p
        ev = c.evidence or {}
        sav_in = int(ev.get("tokens_saved_per_call") or 0)
        sav_out = int(ev.get("estimated_output_tokens_saved") or 0)
        ns = ensure_node_stat(nxt, node)
        ns.mean_prompt_tokens = max(8.0, ns.mean_prompt_tokens - sav_in)
        ns.mean_completion_tokens = max(8.0, ns.mean_completion_tokens - sav_out)
        ns.mean_total_tokens = ns.mean_prompt_tokens + ns.mean_completion_tokens
        node.prompt.estimated_prompt_tokens = int(ev.get("optimized_tokens") or ns.mean_prompt_tokens)
        nxt.effective_prompt_tokens_by_node[nid] = int(ns.mean_prompt_tokens)
        if c.estimated_savings_usd_per_1k_runs > 0 and ns.mean_cost_usd > 0:
            ns.mean_cost_usd = max(0.0, ns.mean_cost_usd - c.estimated_savings_usd_per_1k_runs / 1000.0)
        if c.estimated_latency_reduction_pct > 0 and ns.mean_latency_ms > 0:
            ns.mean_latency_ms = max(20.0, ns.mean_latency_ms * (1.0 - min(0.75, c.estimated_latency_reduction_pct / 100.0)))
        changed = True
    if not changed:
        return state
    return record_step(state, nxt, tier="lowering", pass_name="prompt_optimization", cands=cands, invalidated=["prompts", "prefix_lcp", "tokens"])


def apply_virtual_caching(state: WorkflowState, cands: Sequence[OptimizationCandidate]) -> WorkflowState:
    """Tier 4 (Engine 1 + 7-L1): Apply final prefix reordering & semantic cache onto lowered IR."""
    if not cands:
        return state
    nxt = clone_state(state)
    nmap = nxt.graph.node_map()
    changed = False
    for c in cands:
        if any(is_node_pinned(n, nxt.causal_pins) for n in c.target_nodes):
            continue
        for nid in c.target_nodes:
            node = nmap.get(nid)
            if node is None:
                continue
            ns = ensure_node_stat(nxt, node)
            ns.prefix_cacheable_ratio = max(ns.prefix_cacheable_ratio, 0.75)
            per_n_usd = max(0.0, c.estimated_savings_usd_per_1k_runs) / max(1, len(c.target_nodes))
            if ns.mean_cost_usd > 0 and per_n_usd > 0:
                ns.mean_cost_usd = max(0.0, ns.mean_cost_usd - per_n_usd / 1000.0)
            if c.estimated_latency_reduction_pct > 0 and ns.mean_latency_ms > 0:
                ns.mean_latency_ms = max(20.0, ns.mean_latency_ms * (1.0 - min(0.60, c.estimated_latency_reduction_pct / 100.0)))
            changed = True
    if not changed:
        return state
    return record_step(state, nxt, tier="layout", pass_name="kv_caching", cands=cands, invalidated=["kv_layout"])


def collect_baseline_overlap_cands(
    w0: WorkflowState,
    base_cands: List[OptimizationCandidate],
    surviving_node_ids: Set[str],
    *,
    provider: str,
    catalog_snapshot: Optional[Any] = None,
) -> List[OptimizationCandidate]:
    """Audit baseline overlaps on consolidated/pruned nodes so `detect_plan_conflicts` remains complete."""
    cids = {c.candidate_id for c in base_cands}
    out = list(base_cands)

    def _add(c: OptimizationCandidate) -> None:
        if c.candidate_id not in cids:
            cids.add(c.candidate_id)
            out.append(c)

    for c in analyze_caching_opportunities(w0.graph, w0.stats, w0.traces, provider=provider):
        _add(c)
    removed_ids = {n.node_id for n in w0.graph.nodes} - surviving_node_ids
    if removed_ids:
        sub_g = w0.graph.model_copy(update={"nodes": [n for n in w0.graph.nodes if n.node_id in removed_ids]})
        rc_b, _ = analyze_model_routing(
            sub_g, w0.stats, w0.traces, provider=provider, catalog_snapshot=catalog_snapshot,
            allow_live_fetch=False, allow_legacy_fallback=True, return_audit=True,
        )
        for c in rc_b:
            _add(c)
        for c in analyze_prompt_optimization(sub_g, w0.stats, w0.traces, catalog_snapshot=catalog_snapshot):
            _add(c)
    return out
