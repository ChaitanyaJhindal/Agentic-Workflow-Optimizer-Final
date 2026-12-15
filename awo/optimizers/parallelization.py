"""
Engine 3 Coordinator (`<= 350L`):
Arch 6 Universal Hybrid Parallelization & Concurrency Optimizer
(Tarjan SCC + Relaxed `control_flow` + Scoped Bernstein + 3-State Purity +
Empirical Timestamp Overlap + True CPM + Intra-Node + Speculative + Bounded JEV).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple, Union

from awo.ir.models import (
    AgentNode,
    ExecutionTrace,
    OptimizationCandidate,
    WorkflowGraph,
    WorkflowStats,
)
from awo.ir.parallel_models import ParallelismDiagnostics
from awo.optimizers.parallel_cpm import (
    compute_wave_cpm_delta,
    evaluate_rate_limit_and_kv_guard,
    measure_wave_timestamp_overlap,
)
from awo.optimizers.parallel_graph import (
    build_relaxed_dependency_dag,
    check_bernstein_pair,
    resolve_node_purity_status,
)
from awo.optimizers.parallel_intra import build_intra_node_candidates
from awo.optimizers.parallel_speculative import (
    analyze_speculative_branches,
    disambiguate_ambiguities_bounded,
    disambiguate_ambiguities_bounded_async,
)
from awo.providers.base import BaseLLMProvider


def _has_side_effect_conflict(nodes: List[AgentNode]) -> bool:
    """Backward-compatible helper verifying non-overlapping impure mutations and zero WAW/WAR."""
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if check_bernstein_pair(nodes[i], nodes[j], ordered=False):
                return True
    impure = [n for n in nodes if resolve_node_purity_status(n) == "known_impure"]
    if len(impure) <= 1:
        return False
    seen_effects: Set[str] = set()
    for n in impure:
        effects = {eff for t in n.tools for eff in t.side_effects} or {"mutating_io"}
        if seen_effects & effects:
            return True
        seen_effects.update(effects)
    return False


def _prepare_parallel_analysis(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    max_concurrency: int = 5,
    catalog_snapshot: Optional[object] = None,
) -> Tuple[List[OptimizationCandidate], ParallelismDiagnostics]:
    tr_list = list(traces or [])
    diag = ParallelismDiagnostics(workflow_id=graph.workflow_id)
    nmap = graph.node_map()
    if len(graph.nodes) < 1:
        return [], diag

    lat_map: Dict[str, float] = {
        n.node_id: (
            stats.node_stats[n.node_id].mean_latency_ms
            if n.node_id in stats.node_stats and stats.node_stats[n.node_id].mean_latency_ms > 0
            else 500.0
        )
        for n in graph.nodes
    }
    dag_info = build_relaxed_dependency_dag(graph)
    diag.cyclic_sccs = dag_info["cyclic_sccs"]
    diag.scc_count = len(dag_info["cyclic_sccs"])
    diag.relaxed_control_edges = [f"{u}->{v}" for u, v in sorted(dag_info["relaxed_edges"])]
    diag.bernstein_conflicts = dag_info["conflicts"]

    candidates: List[OptimizationCandidate] = []
    if len(graph.nodes) >= 2:
        par_branch_targets = {e.target_node for e in graph.edges if e.edge_kind == "parallel_branch"}
        _, all_overlap_pairs = measure_wave_timestamp_overlap([n.node_id for n in graph.nodes], tr_list, graph=graph)
        for w_idx, wave in enumerate(dag_info["waves"]):
            non_par_wave = [nid for nid in wave if nid not in par_branch_targets]
            cand_wave = non_par_wave if (len(wave) > len(non_par_wave) and len(non_par_wave) >= 2) else wave
            if len(cand_wave) < 2:
                continue
            ov_ratio, ov_pairs = measure_wave_timestamp_overlap(cand_wave, tr_list, graph=graph)
            if ov_ratio is not None and ov_ratio >= 0.50:
                diag.overlap_suppressed_waves.append(cand_wave)
                continue
            adk_groups = [
                frozenset((nmap[nid].metadata.get("parallel_forensics") or {}).get("adk_parallel_group") or [])
                for nid in cand_wave if nid in nmap
            ]
            if any(len(g) >= 2 and set(cand_wave) <= g for g in adk_groups):
                diag.overlap_suppressed_waves.append(cand_wave)
                continue

            wave_nodes = [nmap[nid] for nid in cand_wave]
            safe_group: List[AgentNode] = []
            for cand_n in wave_nodes:
                if not any(check_bernstein_pair(existing, cand_n, ordered=False) for existing in safe_group):
                    safe_group.append(cand_n)
                else:
                    confs = [c for ex in safe_group for c in check_bernstein_pair(ex, cand_n, ordered=False)]
                    diag.bernstein_conflicts.extend(confs)

            if len(safe_group) < 2 or _has_side_effect_conflict(safe_group):
                continue

            group_ids = [n.node_id for n in safe_group]
            serial_pairs = sum(
                1 for i in range(len(group_ids)) for j in range(i + 1, len(group_ids))
                if (group_ids[i], group_ids[j]) not in all_overlap_pairs
            )
            if serial_pairs == 0:
                diag.overlap_suppressed_waves.append(group_ids)
                continue
            base_cpm, proj_cpm, saved_ms, cpm_pct = compute_wave_cpm_delta(
                graph, group_ids, lat_map, dag_info, already_parallel_pairs=all_overlap_pairs | ov_pairs
            )
            diag.baseline_cpm_ms = max(diag.baseline_cpm_ms, base_cpm)
            if saved_ms <= 0 or cpm_pct < 5.0:
                diag.off_critical_path_rejected.append(group_ids)
                continue

            lats = [lat_map[nid] for nid in group_ids]
            seq_group_ms, par_group_ms = sum(lats), max(lats)
            amdahl_speedup = round(seq_group_ms / max(1.0, par_group_ms), 2)

            purities = {resolve_node_purity_status(n) for n in safe_group}
            all_verified_pure = purities == {"verified_pure"}
            has_opaque = "unknown_opaque" in purities
            has_partial_relaxed = any(
                u in group_ids and v in group_ids for u, v in dag_info["partial_io_relaxed"]
            )
            in_cycle = any(nid in dag_info["cyclic_nodes"] for nid in group_ids)

            cid = f"parallel_wave_{w_idx}"
            rl_warn = evaluate_rate_limit_and_kv_guard(cid, safe_group, stats, max_concurrency=max_concurrency)
            diag.rate_limit_warnings.append(rl_warn)
            if "kv_cold_start_risk" in rl_warn.warning:
                diag.kv_cold_start_warnings.append(rl_warn.warning)

            need_shadow = has_opaque or has_partial_relaxed or in_cycle or not all_verified_pure
            risk = "medium" if (has_opaque or rl_warn.escalated_risk or in_cycle) else "low"
            candidates.append(
                OptimizationCandidate(
                    candidate_id=cid,
                    dimension="parallelization",
                    title=f"Parallelize independent wave {group_ids} ({amdahl_speedup}x branch speedup)",
                    description=(
                        f"Verified zero Bernstein RAW/WAR/WAW interference across {group_ids}; concurrent dispatch "
                        f"cuts critical path by {saved_ms:.0f}ms (-{cpm_pct:.1f}% vs {base_cpm:.0f}ms baseline)."
                    ),
                    target_nodes=group_ids,
                    estimated_latency_reduction_pct=cpm_pct,
                    estimated_token_reduction_pct=0.0,
                    estimated_cost_reduction_pct=0.0,
                    estimated_savings_usd_per_1k_runs=0.0,
                    confidence=0.82 if need_shadow else 0.90,
                    risk_level=risk,  # type: ignore[arg-type]
                    requires_shadow_validation=need_shadow,
                    codemod_specs=[{
                        "type": "parallelize_wave",
                        "nodes": group_ids,
                        "bounded_max_concurrency": rl_warn.bounded_concurrency,
                        "source_files": sorted({n.source_file for n in safe_group if n.source_file}),
                    }],
                    evidence={
                        "wave_index": w_idx,
                        "sequential_ms": round(seq_group_ms, 2),
                        "parallel_ms": round(par_group_ms, 2),
                        "baseline_cpm_ms": base_cpm,
                        "projected_cpm_ms": proj_cpm,
                        "saved_ms": round(saved_ms, 2),
                        "amdahl_speedup": amdahl_speedup,
                        "purity_verified": all_verified_pure,
                        "purity_statuses": {n.node_id: resolve_node_purity_status(n) for n in safe_group},
                        "inside_cyclic_scc": in_cycle,
                        "relaxed_unconditional_control_flow": bool(
                            any(u in group_ids and v in group_ids for u, v in dag_info["relaxed_edges"])
                        ),
                        "bounded_concurrency": rl_warn.bounded_concurrency,
                        "safety_warnings": [rl_warn.warning] if rl_warn.warning else [],
                    },
                )
            )

    if diag.baseline_cpm_ms <= 0:
        diag.baseline_cpm_ms = stats.critical_path_latency_ms or sum(lat_map.values())

    candidates.extend(
        build_intra_node_candidates(
            graph, stats, lat_map, diag.baseline_cpm_ms, diag, max_concurrency=max_concurrency
        )
    )
    if len(graph.nodes) >= 2 and tr_list:
        candidates.extend(
            analyze_speculative_branches(
                graph, stats, tr_list, lat_map, diag.baseline_cpm_ms, diag,
                dag_info=dag_info, catalog_snapshot=catalog_snapshot,
            )
        )
    return candidates, diag


def analyze_parallelization(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
    max_concurrency: int = 5,
    return_diagnostics: bool = False,
    catalog_snapshot: Optional[object] = None,
) -> Union[List[OptimizationCandidate], Tuple[List[OptimizationCandidate], ParallelismDiagnostics]]:
    """Synchronous Arch 6 Engine 3 analyzer (event-loop-safe via `run_coro_safely`)."""
    candidates, diag = _prepare_parallel_analysis(
        graph, stats, traces, max_concurrency=max_concurrency, catalog_snapshot=catalog_snapshot
    )
    disambiguate_ambiguities_bounded(
        graph, candidates, diag, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning
    )
    return (candidates, diag) if return_diagnostics else candidates


async def analyze_parallelization_async(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
    max_concurrency: int = 5,
    return_diagnostics: bool = False,
    catalog_snapshot: Optional[object] = None,
) -> Union[List[OptimizationCandidate], Tuple[List[OptimizationCandidate], ParallelismDiagnostics]]:
    """Native async Arch 6 Engine 3 analyzer safe inside active FastAPI ASGI event loops."""
    candidates, diag = _prepare_parallel_analysis(
        graph, stats, traces, max_concurrency=max_concurrency, catalog_snapshot=catalog_snapshot
    )
    await disambiguate_ambiguities_bounded_async(
        graph, candidates, diag, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning
    )
    return (candidates, diag) if return_diagnostics else candidates
