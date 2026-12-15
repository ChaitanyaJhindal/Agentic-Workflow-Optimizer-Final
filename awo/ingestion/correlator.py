"""
Static-to-Runtime Correlator:
Combines `WorkflowGraph` structure with empirical `ExecutionTrace` spans to compute
per-node percentiles, cost shares, prefix-cacheable ratios, determinism scores,
and Critical Path Method (CPM) bottleneck paths.
"""

from __future__ import annotations

import json
import statistics
from typing import Any, Dict, List, Set

import numpy as np

from awo.ir.models import (
    ExecutionTrace,
    NodeTelemetryStats,
    WorkflowGraph,
    WorkflowStats,
)


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return round(float(values[0]), 3)
    return round(float(np.percentile(values, pct)), 3)


def _compute_critical_path(
    graph: WorkflowGraph,
    node_latencies_ms: Dict[str, float],
) -> tuple[List[str], float]:
    """Longest-path DP over acyclic dependency edges (CPM critical path)."""
    node_ids = [n.node_id for n in graph.nodes]
    if not node_ids:
        return [], 0.0

    preds: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    indeg: Dict[str, int] = {nid: 0 for nid in node_ids}
    succs: Dict[str, List[str]] = {nid: [] for nid in node_ids}
    node_set = set(node_ids)

    for edge in graph.edges:
        if edge.source_node in node_set and edge.target_node in node_set and edge.source_node != edge.target_node:
            if edge.source_node not in preds[edge.target_node]:
                preds[edge.target_node].append(edge.source_node)
                succs[edge.source_node].append(edge.target_node)
                indeg[edge.target_node] += 1

    # Strip DFS back-edges cycle-safely before Kahn longest-path DP
    back_edges: Set[tuple[str, str]] = set()
    dfs_state: Dict[str, int] = {}

    def _mark_back(u: str) -> None:
        dfs_state[u] = 1
        for v in succs.get(u, []):
            st = dfs_state.get(v, 0)
            if st == 1:
                back_edges.add((u, v))
            elif st == 0:
                _mark_back(v)
        dfs_state[u] = 2

    for nid in node_ids:
        if dfs_state.get(nid, 0) == 0:
            _mark_back(nid)
    for u, v in back_edges:
        if v in succs.get(u, []):
            succs[u].remove(v)
        if u in preds.get(v, []):
            preds[v].remove(u)
            indeg[v] = max(0, indeg[v] - 1)

    frontier = [nid for nid, d in indeg.items() if d == 0]
    topo: List[str] = []
    while frontier:
        cur = frontier.pop(0)
        topo.append(cur)
        for nxt in succs[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                frontier.append(nxt)
    if len(topo) < len(node_ids):
        topo.extend([nid for nid in node_ids if nid not in set(topo)])

    dist: Dict[str, float] = {}
    backptr: Dict[str, str] = {}
    for nid in topo:
        w = float(node_latencies_ms.get(nid, 100.0))
        best_prev = ""
        best_val = 0.0
        for p in preds[nid]:
            if dist.get(p, 0.0) > best_val:
                best_val = dist[p]
                best_prev = p
        dist[nid] = best_val + w
        if best_prev:
            backptr[nid] = best_prev

    end_node = max(topo, key=lambda k: dist.get(k, 0.0))
    path: List[str] = []
    cur_id: str = end_node
    seen: Set[str] = set()
    while cur_id and cur_id not in seen:
        seen.add(cur_id)
        path.append(cur_id)
        cur_id = backptr.get(cur_id, "")
    path.reverse()
    return path, round(dist.get(end_node, 0.0), 3)


def correlate_static_and_runtime(
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
) -> WorkflowStats:
    """Correlate AST/Polyglot WorkflowGraph with historical ExecutionTraces."""
    if not traces:
        cpm_nodes, cpm_ms = _compute_critical_path(graph, {n.node_id: 500.0 for n in graph.nodes})
        node_stats = {}
        for n in graph.nodes:
            sys_len = len(n.prompt.system_prompt)
            tot_len = max(1, sys_len + len(n.prompt.user_prompt_template))
            pref_ratio = round(min(1.0, n.prompt.static_prefix_chars / tot_len), 3) if n.prompt.static_prefix_chars else 0.0
            node_stats[n.node_id] = NodeTelemetryStats(
                node_id=n.node_id,
                prefix_cacheable_ratio=pref_ratio,
                observed_models=[n.model.model_id] if n.model.model_id else [],
            )
        return WorkflowStats(
            workflow_id=graph.workflow_id,
            critical_path_nodes=cpm_nodes,
            critical_path_latency_ms=cpm_ms,
            node_stats=node_stats,
        )

    ok_traces = [t for t in traces if str(t.status).upper() in ("SUCCESS", "OK")]
    ref_traces = ok_traces or traces

    buckets: Dict[str, Dict[str, Any]] = {}
    for n in graph.nodes:
        buckets[n.node_id] = {
            "latencies": [],
            "ptok": [],
            "ctok": [],
            "ttok": [],
            "costs": [],
            "models": set(),
            "outputs": [],
            "prompt_texts": [],
            "cached_ratios": [],
        }

    for tr in ref_traces:
        for sp in tr.spans:
            nid = sp.node_id
            b = buckets.setdefault(
                nid,
                {
                    "latencies": [],
                    "ptok": [],
                    "ctok": [],
                    "ttok": [],
                    "costs": [],
                    "models": set(),
                    "outputs": [],
                    "prompt_texts": [],
                    "cached_ratios": [],
                },
            )
            b["latencies"].append(float(sp.latency_ms))
            b["ptok"].append(float(sp.prompt_tokens))
            b["ctok"].append(float(sp.completion_tokens))
            b["ttok"].append(float(sp.total_tokens))
            b["costs"].append(float(sp.cost_usd))
            if sp.model_id:
                b["models"].add(str(sp.model_id))
            if sp.output_payload is not None:
                b["outputs"].append(json.dumps(sp.output_payload, sort_keys=True, default=str))
            if sp.prompt_text:
                b["prompt_texts"].append(sp.prompt_text)
            if sp.prompt_tokens > 0 and sp.cached_tokens > 0:
                b["cached_ratios"].append(min(1.0, sp.cached_tokens / sp.prompt_tokens))

    total_mean_cost = sum(
        statistics.mean(b["costs"]) for b in buckets.values() if b["costs"]
    )
    node_stats: Dict[str, NodeTelemetryStats] = {}
    node_map = graph.node_map()
    lat_for_cpm: Dict[str, float] = {}
    weighted_pref_sum = 0.0
    weighted_pref_den = 0.0

    for nid, b in buckets.items():
        lats = b["latencies"]
        mean_lat = round(statistics.mean(lats), 3) if lats else 0.0
        mean_pt = round(statistics.mean(b["ptok"]), 2) if b["ptok"] else 0.0
        mean_ct = round(statistics.mean(b["ctok"]), 2) if b["ctok"] else 0.0
        mean_tt = round(statistics.mean(b["ttok"]), 2) if b["ttok"] else 0.0
        mean_cost = round(statistics.mean(b["costs"]), 8) if b["costs"] else 0.0
        share = round((mean_cost / total_mean_cost) * 100.0, 2) if total_mean_cost > 0 else 0.0

        # Estimate prefix cacheable ratio from static node info or runtime cache tokens / repeated prefixes
        pref_ratio = 0.0
        static_n = node_map.get(nid)
        if b["cached_ratios"]:
            pref_ratio = round(statistics.mean(b["cached_ratios"]), 3)
        elif static_n and static_n.prompt.static_prefix_chars > 0:
            tot_c = max(1, len(static_n.prompt.system_prompt) + len(static_n.prompt.user_prompt_template))
            pref_ratio = round(min(1.0, static_n.prompt.static_prefix_chars / tot_c), 3)
        elif len(b["prompt_texts"]) >= 2:
            # Measure longest common character prefix across observed prompts
            p0 = b["prompt_texts"][0]
            lcp = len(p0)
            for p_other in b["prompt_texts"][1:]:
                k = 0
                limit = min(lcp, len(p_other))
                while k < limit and p0[k] == p_other[k]:
                    k += 1
                lcp = k
            avg_p = max(1.0, statistics.mean(len(x) for x in b["prompt_texts"]))
            pref_ratio = round(min(1.0, lcp / avg_p), 3)

        det_score = 0.0
        if len(b["outputs"]) >= 2:
            uniq = len(set(b["outputs"]))
            det_score = round(max(0.0, 1.0 - (uniq - 1) / len(b["outputs"])), 3)

        node_stats[nid] = NodeTelemetryStats(
            node_id=nid,
            call_count=len(lats),
            mean_latency_ms=mean_lat,
            p50_latency_ms=_percentile(lats, 50),
            p95_latency_ms=_percentile(lats, 95),
            mean_prompt_tokens=mean_pt,
            mean_completion_tokens=mean_ct,
            mean_total_tokens=mean_tt,
            mean_cost_usd=mean_cost,
            cost_share_pct=share,
            prefix_cacheable_ratio=pref_ratio,
            output_determinism_score=det_score,
            observed_models=sorted(b["models"]),
        )
        lat_for_cpm[nid] = mean_lat if mean_lat > 0 else 100.0
        weighted_pref_sum += pref_ratio * max(1.0, mean_pt)
        weighted_pref_den += max(1.0, mean_pt)

    cpm_nodes, cpm_ms = _compute_critical_path(graph, lat_for_cpm)
    wf_lats = [float(t.total_latency_ms) for t in ref_traces if t.total_latency_ms > 0]
    wf_toks = [float(t.total_tokens) for t in ref_traces]
    wf_costs = [float(t.total_cost_usd) for t in ref_traces]

    return WorkflowStats(
        workflow_id=graph.workflow_id,
        trace_count=len(traces),
        successful_traces=len(ok_traces),
        mean_latency_ms=round(statistics.mean(wf_lats), 3) if wf_lats else 0.0,
        p95_latency_ms=_percentile(wf_lats, 95),
        mean_tokens=round(statistics.mean(wf_toks), 2) if wf_toks else 0.0,
        mean_cost_usd=round(statistics.mean(wf_costs), 8) if wf_costs else 0.0,
        critical_path_nodes=cpm_nodes,
        critical_path_latency_ms=cpm_ms,
        prefix_cacheable_ratio=round(weighted_pref_sum / weighted_pref_den, 3) if weighted_pref_den > 0 else 0.0,
        node_stats=node_stats,
    )
