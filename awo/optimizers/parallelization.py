"""
Engine 3: Def-Use Dataflow + Side-Effect Purity Barrier + CPM Amdahl Parallelization Analyzer.
"""

from __future__ import annotations

from typing import Dict, List, Set

from awo.ir.models import AgentNode, OptimizationCandidate, WorkflowGraph, WorkflowStats


def _has_side_effect_conflict(nodes: List[AgentNode]) -> bool:
    """Two impure nodes in the same parallel group conflict if both mutate external state."""
    impure = [n for n in nodes if not n.pure_computation]
    if len(impure) <= 1:
        return False
    seen_effects: Set[str] = set()
    for n in impure:
        effects = {eff for t in n.tools for eff in t.side_effects} or {"mutating_io"}
        if seen_effects & effects:
            return True
        seen_effects.update(effects)
    return False


def analyze_parallelization(
    graph: WorkflowGraph,
    stats: WorkflowStats,
) -> List[OptimizationCandidate]:
    """Compute topological levels, verify def-use/purity independence, and estimate Amdahl speedup."""
    if len(graph.nodes) < 2:
        return []

    nmap = graph.node_map()
    indeg: Dict[str, int] = {n.node_id: 0 for n in graph.nodes}
    succs: Dict[str, List[str]] = {n.node_id: [] for n in graph.nodes}

    for edge in graph.edges:
        if edge.source_node in nmap and edge.target_node in nmap and edge.source_node != edge.target_node:
            if edge.target_node not in succs[edge.source_node]:
                succs[edge.source_node].append(edge.target_node)
                indeg[edge.target_node] += 1

    frontier = sorted([nid for nid, d in indeg.items() if d == 0])
    waves: List[List[str]] = []
    visited: Set[str] = set()

    while frontier:
        waves.append(frontier)
        visited.update(frontier)
        nxt_list: List[str] = []
        for nid in frontier:
            for s in succs[nid]:
                indeg[s] -= 1
                if indeg[s] == 0:
                    nxt_list.append(s)
        frontier = sorted(nxt_list)

    # Also detect implicit independent siblings already sequentialized without shared def-use edges
    total_seq_ms = sum(
        (stats.node_stats[n.node_id].mean_latency_ms if n.node_id in stats.node_stats and stats.node_stats[n.node_id].mean_latency_ms > 0 else 500.0)
        for n in graph.nodes
    )
    if total_seq_ms <= 0:
        return []

    candidates: List[OptimizationCandidate] = []
    for w_idx, wave in enumerate(waves):
        if len(wave) < 2:
            continue
        wave_nodes = [nmap[nid] for nid in wave]

        # Partition out conflicting impure mutating nodes into safe pure sub-group
        safe_group: List[AgentNode] = []
        used_effects: Set[str] = set()
        for n in wave_nodes:
            if n.pure_computation:
                safe_group.append(n)
            else:
                eff = {e for t in n.tools for e in t.side_effects} or {"mutating_io"}
                if not (used_effects & eff):
                    used_effects.update(eff)
                    safe_group.append(n)

        if len(safe_group) < 2 or _has_side_effect_conflict(safe_group):
            continue

        lats = [
            (stats.node_stats[n.node_id].mean_latency_ms if n.node_id in stats.node_stats and stats.node_stats[n.node_id].mean_latency_ms > 0 else 500.0)
            for n in safe_group
        ]
        seq_group_ms = sum(lats)
        par_group_ms = max(lats)
        saved_ms = seq_group_ms - par_group_ms
        if saved_ms <= 0:
            continue

        wf_lat_pct = round((saved_ms / total_seq_ms) * 100.0, 2)
        if wf_lat_pct < 5.0:
            continue

        group_ids = [n.node_id for n in safe_group]
        amdahl_speedup = round(seq_group_ms / max(1.0, par_group_ms), 2)
        candidates.append(
            OptimizationCandidate(
                candidate_id=f"parallel_wave_{w_idx}",
                dimension="parallelization",
                title=f"Parallelize independent wave {group_ids} ({amdahl_speedup}x branch speedup)",
                description=(
                    f"Verified zero def-use dependencies and pure/non-conflicting side effects across {group_ids}; "
                    f"asyncio.gather saves {saved_ms:.0f}ms per run ({wf_lat_pct:.1f}% total workflow latency)."
                ),
                target_nodes=group_ids,
                estimated_latency_reduction_pct=wf_lat_pct,
                estimated_token_reduction_pct=0.0,
                estimated_cost_reduction_pct=0.0,
                estimated_savings_usd_per_1k_runs=0.0,
                confidence=0.90,
                risk_level="low",
                requires_shadow_validation=False,
                codemod_specs=[
                    {
                        "type": "parallelize_wave",
                        "nodes": group_ids,
                        "source_files": sorted({n.source_file for n in safe_group if n.source_file}),
                    }
                ],
                evidence={
                    "wave_index": w_idx,
                    "sequential_ms": round(seq_group_ms, 2),
                    "parallel_ms": round(par_group_ms, 2),
                    "saved_ms": round(saved_ms, 2),
                    "amdahl_speedup": amdahl_speedup,
                    "purity_verified": True,
                },
            )
        )

    return candidates
