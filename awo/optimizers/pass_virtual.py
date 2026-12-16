"""
Pure Virtual IR State Transformers for `AWOPassManager` (`<= 310L`).
Applies each optimization engine's verified candidate deltas onto a deep-copied
`WorkflowState`, recording exact cost/latency/token deltas without double-counting.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

from awo.ir.context_models import DeepContextAuditReport
from awo.ir.models import AgentNode, DataEdge, ModelConfig, OptimizationCandidate, PromptTemplate
from awo.optimizers.consolidation_combiner import materialize_consolidated_graph
from awo.optimizers.consolidation_models import ConsolidationPlan
from awo.optimizers.pass_models import WorkflowState, compute_state_latency_ms, is_node_pinned
from awo.optimizers.pass_virtual_lower import (
    apply_virtual_caching,
    apply_virtual_model_routing,
    apply_virtual_prompt_opt,
    clone_state,
    ensure_node_stat,
    record_step,
)


_clone_state = clone_state
_ensure_node_stat = ensure_node_stat
_record_step = record_step


def apply_virtual_handoff(state: WorkflowState, cands: Sequence[OptimizationCandidate]) -> WorkflowState:
    """Tier 1 (Engine 6): Shrink inter-agent fields & consumer prompt tokens."""
    if not cands:
        return state
    nxt = _clone_state(state)
    nmap = nxt.graph.node_map()
    changed = False
    for c in cands:
        if any(is_node_pinned(n, nxt.causal_pins) for n in c.target_nodes):
            continue
        ev = c.evidence or {}
        cons_id = str(ev.get("consumer") or (c.target_nodes[-1] if c.target_nodes else ""))
        pruned = {str(f) for f in (ev.get("pruned_fields") or [])}
        cons = nmap.get(cons_id)
        if cons is not None and pruned:
            cons.input_fields = [f for f in cons.input_fields if f not in pruned]
            for e in nxt.graph.edges:
                if e.target_node == cons_id and e.fields_passed:
                    e.fields_passed = [f for f in e.fields_passed if f not in pruned]
        tok_sav = int(ev.get("estimated_tokens_saved") or 0)
        if cons is not None:
            ns = _ensure_node_stat(nxt, cons)
            if tok_sav > 0 and ns.mean_prompt_tokens > 0:
                old_pt = ns.mean_prompt_tokens
                ns.mean_prompt_tokens = max(32.0, old_pt - tok_sav)
                ns.mean_total_tokens = ns.mean_prompt_tokens + ns.mean_completion_tokens
                cons.prompt.estimated_prompt_tokens = int(ns.mean_prompt_tokens)
                nxt.effective_prompt_tokens_by_node[cons_id] = int(ns.mean_prompt_tokens)
            if ns.mean_cost_usd > 0 and c.estimated_savings_usd_per_1k_runs > 0:
                ns.mean_cost_usd = max(0.0, ns.mean_cost_usd - c.estimated_savings_usd_per_1k_runs / 1000.0)
            changed = True
    if not changed:
        return state
    return _record_step(state, nxt, tier="canonicalize", pass_name="data_handoff", cands=cands, invalidated=["tokens", "prompt_size"])


def apply_virtual_context_bloat(
    state: WorkflowState,
    cands: Sequence[OptimizationCandidate],
    ctx_report: Optional[DeepContextAuditReport] = None,
) -> WorkflowState:
    """Tier 1 (Engine 7 shrinkage): Strip dead context/turn/retry bloat and append causal pins."""
    nxt = _clone_state(state)
    new_pins = [p.block_id for p in (ctx_report.causal_pin_ledger if ctx_report else []) if p.block_id not in nxt.causal_pins]
    if new_pins:
        nxt.causal_pins.extend(new_pins)
    shrink_cands = [c for c in cands if (c.evidence or {}).get("subtype") != "ctx_prefix_sabotage"]
    nmap = nxt.graph.node_map()
    bucket_waste = {bk.node_id: max(0, bk.estimated_waste_tokens) for bk in (ctx_report.bucket_table if ctx_report else [])}
    node_tok_sav: Dict[str, int] = dict(bucket_waste)
    node_usd_sav: Dict[str, float] = {}
    for c in shrink_cands:
        if any(is_node_pinned(n, nxt.causal_pins) for n in c.target_nodes):
            continue
        ev = c.evidence or {}
        tok = int(ev.get("tokens_saved") or ev.get("estimated_tokens_saved") or 0)
        per_n_usd = max(0.0, c.estimated_savings_usd_per_1k_runs) / max(1, len(c.target_nodes))
        for nid in c.target_nodes:
            if nid not in bucket_waste and tok > 0:
                node_tok_sav[nid] = node_tok_sav.get(nid, 0) + tok
            node_usd_sav[nid] = node_usd_sav.get(nid, 0.0) + per_n_usd

    applied_any = bool(new_pins)
    for nid, sav_tok in node_tok_sav.items():
        node = nmap.get(nid)
        if node is None or is_node_pinned(nid, nxt.causal_pins):
            continue
        ns = _ensure_node_stat(nxt, node)
        if sav_tok > 0:
            ns.mean_prompt_tokens = max(32.0, ns.mean_prompt_tokens - sav_tok)
            ns.mean_total_tokens = ns.mean_prompt_tokens + ns.mean_completion_tokens
            node.prompt.estimated_prompt_tokens = int(ns.mean_prompt_tokens)
            nxt.effective_prompt_tokens_by_node[nid] = int(ns.mean_prompt_tokens)
            applied_any = True
        usd_s = node_usd_sav.get(nid, 0.0)
        if ns.mean_cost_usd > 0 and usd_s > 0:
            ns.mean_cost_usd = max(0.0, ns.mean_cost_usd - usd_s / 1000.0)
            applied_any = True
    if not applied_any:
        return state
    return _record_step(state, nxt, tier="canonicalize", pass_name="context_bloat", cands=shrink_cands, invalidated=["tokens", "prompt_size", "prefix_lcp"])


def apply_virtual_prune_and_rules(state: WorkflowState, cands: Sequence[OptimizationCandidate]) -> WorkflowState:
    """Tier 1 (Engine 5a): Compile deterministic rules, prune passthrough wrappers, drop spatial edges."""
    if not cands:
        return state
    nxt = _clone_state(state)
    nmap = nxt.graph.node_map()
    removed_nodes: set[str] = set()
    changed = False
    for c in cands:
        if any(is_node_pinned(n, nxt.causal_pins) for n in c.target_nodes):
            continue
        sub = (c.evidence or {}).get("subtype")
        if sub == "deterministic_compile":
            for nid in c.target_nodes:
                node = nmap.get(nid)
                if node is None:
                    continue
                node.kind = "deterministic"
                node.model.model_id = "deterministic_code"
                ns = _ensure_node_stat(nxt, node)
                ns.mean_cost_usd = 0.0
                ns.mean_prompt_tokens = 0.0
                ns.mean_completion_tokens = 0.0
                ns.mean_total_tokens = 0.0
                ns.mean_latency_ms = min(ns.mean_latency_ms, 5.0)
                changed = True
        elif sub == "prune_passthrough":
            for nid in c.target_nodes:
                if nid not in nmap:
                    continue
                inc = [e for e in nxt.graph.edges if e.target_node == nid]
                out = [e for e in nxt.graph.edges if e.source_node == nid]
                bridged = [DataEdge(source_node=ei.source_node, target_node=eo.target_node, fields_passed=list(eo.fields_passed or ei.fields_passed), fields_consumed=list(eo.fields_consumed)) for ei in inc for eo in out if ei.source_node != eo.target_node]
                nxt.graph.edges = [e for e in nxt.graph.edges if e.source_node != nid and e.target_node != nid] + bridged
                removed_nodes.add(nid)
                nxt.stats.node_stats.pop(nid, None)
                changed = True
        elif sub == "agentprune_spatial_edge":
            pe = (c.evidence or {}).get("pruned_edge") or {}
            src_n, dst_n = pe.get("source"), pe.get("target")
            if src_n and dst_n:
                nxt.graph.edges = [e for e in nxt.graph.edges if not (e.source_node == src_n and e.target_node == dst_n)]
                changed = True
    if removed_nodes:
        nxt.graph.nodes = [n for n in nxt.graph.nodes if n.node_id not in removed_nodes]
    for n in nxt.graph.nodes:
        n.dependencies = sorted({e.source_node for e in nxt.graph.edges if e.target_node == n.node_id})
    if not changed:
        return state
    return _record_step(state, nxt, tier="canonicalize", pass_name="topology_prune_rules", cands=cands, invalidated=["graph", "tokens", "critical_path"])


def apply_virtual_consolidation(
    state: WorkflowState,
    cands: Sequence[OptimizationCandidate],
    cons_plan: Optional[ConsolidationPlan] = None,
) -> WorkflowState:
    """Tier 2 (Engine 5b): Materialize consolidated super-nodes onto IR preserving latency telemetry."""
    segs = [s for s in (cons_plan.segments if cons_plan else []) if len(s.segment_nodes) >= 2]
    if not segs and not cands:
        return state
    nxt = _clone_state(state)
    old_stats = state.stats.node_stats
    if segs:
        new_g, new_s = materialize_consolidated_graph(nxt.graph, nxt.stats, segs, nxt.traces)
        nxt.graph = new_g
        nxt.stats = new_s
        for seg in segs:
            mid = seg.composite_prompt_spec.merged_node_id
            m_node = nxt.graph.node_map().get(mid)
            if m_node is not None:
                m_node.metadata["merged_from"] = list(seg.segment_nodes)
            lats = [float(old_stats[sid].mean_latency_ms) for sid in seg.segment_nodes if sid in old_stats and old_stats[sid].mean_latency_ms > 0]
            ns = new_s.node_stats.get(mid)
            if ns is not None and lats:
                ns.mean_latency_ms = max(max(lats), sum(lats) - 120.0 * max(0, len(lats) - 1))
            for sid in seg.segment_nodes:
                nxt.effective_prompt_tokens_by_node.pop(sid, None)
                nxt.effective_model_by_node.pop(sid, None)
            nxt.effective_prompt_tokens_by_node[mid] = seg.deduped_prompt_tokens
            nxt.effective_model_by_node[mid] = seg.target_model_id
    else:
        for c in cands:
            sp = next((s for s in c.codemod_specs if s.get("type") == "consolidate_nodes"), None)
            tgts = list(c.target_nodes)
            if sp is None or len(tgts) < 2:
                continue
            nmap = nxt.graph.node_map()
            members = [nmap[nid] for nid in tgts if nid in nmap]
            if len(members) < 2:
                continue
            mid = f"merged_{'_'.join(tgts)}"
            head = members[0]
            merged_node = AgentNode(
                node_id=mid, label=mid, framework=head.framework, kind="llm_call",
                model=ModelConfig(provider=head.model.provider, model_id=str(sp.get("target_model") or head.model.model_id)),
                prompt=PromptTemplate(system_prompt=str(sp.get("composite_prompt") or head.prompt.system_prompt), output_schema_fields=list(sp.get("required_outputs") or members[-1].output_fields)),
                input_fields=list(sp.get("required_inputs") or head.input_fields),
                output_fields=list(sp.get("required_outputs") or members[-1].output_fields),
                source_file=head.source_file, pure_computation=True, metadata={"merged_from": tgts},
            )
            tset = set(tgts)
            nxt.graph.nodes = [n for n in nxt.graph.nodes if n.node_id not in tset] + [merged_node]
            nxt.graph.edges = [e.model_copy(update={"source_node": mid if e.source_node in tset else e.source_node, "target_node": mid if e.target_node in tset else e.target_node}) for e in nxt.graph.edges if not (e.source_node in tset and e.target_node in tset)]
            for sid in tgts:
                nxt.stats.node_stats.pop(sid, None)
    return _record_step(state, nxt, tier="topology", pass_name="agent_consolidation", cands=cands, invalidated=["graph", "models", "prompts", "prefix_lcp"])


def apply_virtual_parallelization(state: WorkflowState, cands: Sequence[OptimizationCandidate]) -> WorkflowState:
    """Tier 2 (Engine 3): Mark wave siblings for concurrent critical-path execution."""
    if not cands:
        return state
    nxt = _clone_state(state)
    nmap = nxt.graph.node_map()
    changed = False
    for c in cands:
        if any(is_node_pinned(n, nxt.causal_pins) for n in c.target_nodes):
            continue
        is_spec = c.estimated_savings_usd_per_1k_runs < 0 or (c.evidence or {}).get("subtype") == "speculative_readonly_overlap"
        if is_spec:
            continue
        if len(c.target_nodes) >= 2:
            for nid in c.target_nodes:
                if nid in nmap:
                    nmap[nid].metadata["parallel_wave_id"] = c.candidate_id
                    changed = True
        elif c.target_nodes and c.estimated_latency_reduction_pct > 0:
            node = nmap.get(c.target_nodes[0])
            if node is not None:
                ns = _ensure_node_stat(nxt, node)
                ns.mean_latency_ms = max(20.0, ns.mean_latency_ms * (1.0 - min(0.75, c.estimated_latency_reduction_pct / 100.0)))
                changed = True
    if not changed:
        return state
    nxt.stats.mean_latency_ms = compute_state_latency_ms(nxt.graph, nxt.stats)
    return _record_step(state, nxt, tier="topology", pass_name="parallelization", cands=cands, invalidated=["critical_path", "latency"])


def apply_virtual_wave_candidates(state: WorkflowState, wave_cands: Sequence[OptimizationCandidate]) -> WorkflowState:
    """Apply a verified MCP Wave-1 candidate batch onto `WorkflowState` cleanly in causal order."""
    cur = state
    by_dim: Dict[str, List[OptimizationCandidate]] = {}
    for c in wave_cands:
        by_dim.setdefault(c.dimension, []).append(c)
    if by_dim.get("data_handoff"):
        cur = apply_virtual_handoff(cur, by_dim["data_handoff"])
    if by_dim.get("context_bloat"):
        cur = apply_virtual_context_bloat(cur, by_dim["context_bloat"])
    topo_prunes = [c for c in by_dim.get("topology", []) if (c.evidence or {}).get("subtype") != "dp_chain_consolidation"]
    topo_cons = [c for c in by_dim.get("topology", []) if (c.evidence or {}).get("subtype") == "dp_chain_consolidation"]
    if topo_prunes:
        cur = apply_virtual_prune_and_rules(cur, topo_prunes)
    if topo_cons:
        cur = apply_virtual_consolidation(cur, topo_cons)
    if by_dim.get("parallelization"):
        cur = apply_virtual_parallelization(cur, by_dim["parallelization"])
    if by_dim.get("model_routing"):
        cur = apply_virtual_model_routing(cur, by_dim["model_routing"])
    if by_dim.get("prompt_optimization"):
        cur = apply_virtual_prompt_opt(cur, by_dim["prompt_optimization"])
    if by_dim.get("caching"):
        cur = apply_virtual_caching(cur, by_dim["caching"])
    return cur
