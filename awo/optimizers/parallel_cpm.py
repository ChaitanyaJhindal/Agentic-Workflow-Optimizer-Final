"""
Engine 3 Layer 2 CPM, Timestamp Overlap & Rate-Limit/KV Guard Engine (`<= 350L`):
Computes baseline-vs-projected Critical Path Method (CPM) makespan deltas,
empirically suppresses waves already running concurrently in trace timestamps,
and escalates risk on fan-out bursts sharing large cold static prefixes.
"""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.ingestion.timestamp_utils import compute_interval_overlap_ratio
from awo.ir.models import AgentNode, ExecutionTrace, WorkflowGraph, WorkflowStats
from awo.ir.parallel_models import ParallelRateLimitWarning


def measure_wave_timestamp_overlap(
    wave_ids: List[str],
    traces: List[ExecutionTrace],
    *,
    graph: Optional[WorkflowGraph] = None,
) -> Tuple[Optional[float], Set[Tuple[str, str]]]:
    """Detect whether spans in `wave_ids` already execute concurrently (`>= 0.50` interval overlap)."""
    already_pairs: Set[Tuple[str, str]] = set()
    ratios: List[float] = []
    wset = set(wave_ids)
    for tr in traces:
        by_node: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        for sp in tr.spans:
            if sp.node_id in wset and sp.start_time_ns > 0 and sp.end_time_ns > sp.start_time_ns:
                by_node[sp.node_id].append((sp.start_time_ns, sp.end_time_ns))
        present = sorted(by_node)
        for i in range(len(present)):
            for j in range(i + 1, len(present)):
                ov = compute_interval_overlap_ratio(by_node[present[i]], by_node[present[j]])
                if ov is not None:
                    ratios.append(ov)
                    if ov >= 0.50:
                        already_pairs.add((present[i], present[j]))
                        already_pairs.add((present[j], present[i]))
    if ratios:
        return round(sum(ratios) / len(ratios), 4), already_pairs

    if graph is not None:
        nmap = graph.node_map()
        pair_map: Dict[str, float] = {}
        probe_ovs: List[float] = []
        for nid in wave_ids:
            if nid not in nmap:
                continue
            pf = nmap[nid].metadata.get("parallel_forensics") or {}
            if isinstance(pf.get("pair_overlaps"), dict):
                for pk, pv in pf["pair_overlaps"].items():
                    if isinstance(pv, (int, float)):
                        pair_map[str(pk)] = max(pair_map.get(str(pk), 0.0), float(pv))
            if pf.get("telemetry_overlap_ratio") is not None:
                probe_ovs.append(float(pf["telemetry_overlap_ratio"]))
        matched_vals: List[float] = []
        for i in range(len(wave_ids)):
            for j in range(i + 1, len(wave_ids)):
                a, b = wave_ids[i], wave_ids[j]
                pk = f"{min(a, b)}||{max(a, b)}"
                if pk in pair_map:
                    ov_v = pair_map[pk]
                    matched_vals.append(ov_v)
                    if ov_v >= 0.50:
                        already_pairs.add((a, b))
                        already_pairs.add((b, a))
        if matched_vals:
            return round(sum(matched_vals) / len(matched_vals), 4), already_pairs
        if probe_ovs:
            mean_ov = round(sum(probe_ovs) / len(probe_ovs), 4)
            if mean_ov >= 0.50:
                for i in range(len(wave_ids)):
                    for j in range(i + 1, len(wave_ids)):
                        already_pairs.add((wave_ids[i], wave_ids[j]))
                        already_pairs.add((wave_ids[j], wave_ids[i]))
            return mean_ov, already_pairs
    return None, already_pairs


def dag_cpm_ms(node_ids: List[str], edges: Set[Tuple[str, str]], lat_map: Dict[str, float]) -> float:
    preds: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    succs: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    indeg: Dict[str, int] = {nid: 0 for nid in node_ids}
    for u, v in sorted(edges):
        if u in preds and v in preds and u != v and v not in succs[u]:
            preds[v].append(u)
            succs[u].append(v)
            indeg[v] += 1
    frontier = sorted(nid for nid, d in indeg.items() if d == 0)
    topo: List[str] = []
    while frontier:
        u = frontier.pop(0)
        topo.append(u)
        for v in succs[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                frontier.append(v)
    dist: Dict[str, float] = {}
    for nid in topo:
        dist[nid] = max((dist.get(p, 0.0) for p in preds[nid]), default=0.0) + lat_map.get(nid, 500.0)
    return round(max(dist.values(), default=0.0), 3)


_dag_cpm_ms = dag_cpm_ms


def compute_wave_cpm_delta(
    graph: WorkflowGraph,
    wave_ids: List[str],
    lat_map: Dict[str, float],
    dag_info: Dict[str, Any],
    *,
    already_parallel_pairs: Set[Tuple[str, str]],
) -> Tuple[float, float, float, float]:
    """Compute exact `(baseline_cpm_ms, projected_cpm_ms, saved_ms, cpm_pct)` keeping relaxed `control_flow` in `E_base`."""
    node_ids = [n.node_id for n in graph.nodes]
    wave_set = set(wave_ids)
    e_base: Set[Tuple[str, str]] = set(dag_info["fwd_edges"])
    obs_edges: Set[Tuple[str, str]] = set()
    for e in graph.edges:
        if e.edge_kind == "observed_execution_order" and e.source_node in lat_map and e.target_node in lat_map:
            pair, rev = (e.source_node, e.target_node), (e.target_node, e.source_node)
            if pair not in already_parallel_pairs and rev not in already_parallel_pairs and rev not in e_base:
                obs_edges.add(pair)
                e_base.add(pair)

    par_branch_pairs = {(e.source_node, e.target_node) for e in graph.edges if e.edge_kind == "parallel_branch"}
    par_branch_targets = {t for _, t in par_branch_pairs}
    has_internal = any(u in wave_set and v in wave_set for u, v in e_base)
    serial_wave_edges: Set[Tuple[str, str]] = set()
    if not has_internal:
        non_par_wave = [nid for nid in wave_ids if nid not in par_branch_targets]
        for a, b in zip(non_par_wave, non_par_wave[1:]):
            if (a, b) not in already_parallel_pairs and (a, b) not in par_branch_pairs:
                serial_wave_edges.add((a, b))
                e_base.add((a, b))

    e_proj = {
        (u, v) for u, v in e_base
        if not (
            u in wave_set and v in wave_set and (
                (u, v) in dag_info["relaxed_edges"] or (u, v) in obs_edges or (u, v) in serial_wave_edges
            )
        )
    }

    e_base_clean: Set[Tuple[str, str]] = set()
    adj_tmp: Dict[str, List[str]] = defaultdict(list)
    for u, v in sorted(e_base):
        seen_t: Set[str] = set()
        stk = [v]
        creates_cycle = False
        while stk:
            cur = stk.pop()
            if cur == u:
                creates_cycle = True
                break
            if cur not in seen_t:
                seen_t.add(cur)
                stk.extend(adj_tmp.get(cur, []))
        if not creates_cycle:
            e_base_clean.add((u, v))
            adj_tmp[u].append(v)

    base_cpm = dag_cpm_ms(node_ids, e_base_clean, lat_map)
    proj_cpm = dag_cpm_ms(node_ids, e_proj & e_base_clean, lat_map)
    saved = max(0.0, round(base_cpm - proj_cpm, 3))
    pct = round((saved / max(1.0, base_cpm)) * 100.0, 2)
    return base_cpm, proj_cpm, saved, pct


def evaluate_rate_limit_and_kv_guard(
    cid: str,
    nodes: List[AgentNode],
    stats: WorkflowStats,
    *,
    max_concurrency: int = 5,
    fan_out_override: int | None = None,
) -> ParallelRateLimitWarning:
    """Escalate risk to `'medium'` when fan_out >= 5 on nodes sharing >= 1024 static prefix tokens."""
    fan_out = max(1, fan_out_override if fan_out_override is not None else len(nodes))
    max_pref = 0
    for n in nodes:
        ns = stats.node_stats.get(n.node_id)
        raw_sys = n.prompt.system_prompt or ""
        sys_prefix_chars = n.prompt.static_prefix_chars or (len(raw_sys.split("{", 1)[0]) if raw_sys else 0)
        static_tok = max(
            int(sys_prefix_chars // 4),
            int((ns.mean_prompt_tokens * ns.prefix_cacheable_ratio) if ns else 0),
        )
        max_pref = max(max_pref, static_tok)

    warns: List[str] = []
    escalate = False
    if fan_out >= max_concurrency:
        warns.append(f"fan_out_burst={fan_out}: enforce bounded asyncio.Semaphore({min(fan_out, max_concurrency)})")
    if fan_out >= 5 and max_pref >= 1024:
        escalate = True
        warns.append(f"kv_cold_start_risk (static_prefix={max_pref} tok >= 1024 across fan_out={fan_out}): warm prefix before parallel dispatch")

    return ParallelRateLimitWarning(
        candidate_id=cid,
        fan_out_width=fan_out,
        bounded_concurrency=min(fan_out, max_concurrency),
        shared_static_prefix_tokens=max_pref,
        escalated_risk=escalate,
        warning="; ".join(warns),
    )
