"""
Engine 5 Helper (`<= 230L`): AgentPrune Spatio-Temporal Topology Pruning
(Zhang et al., 2024 — One-Shot Spatial Redundant Edge & Temporal Early-Exit Convergence Pruning).
"""

from __future__ import annotations

from collections import deque
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.evaluation.equivalence import compute_tier1_equivalence, compute_tier2_cosine
from awo.ir.models import ExecutionTrace, OptimizationCandidate, SpanRecord, WorkflowGraph, WorkflowStats
from awo.providers.base import estimate_cost_usd

_IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{2,}|\d{3,}")


def _ident_set(val: Any) -> Set[str]:
    if val is None:
        return set()
    return {m.lower() for m in _IDENT_RE.findall(str(val))}


def _alt_path_exists(
    out_map: Dict[str, List[str]],
    src: str,
    dst: str,
) -> Tuple[bool, List[str]]:
    """BFS for any path `src -> ... -> dst` ignoring direct edge `(src, dst)`."""
    q: deque[Tuple[str, List[str]]] = deque()
    for nxt in out_map.get(src) or []:
        if nxt != dst:
            q.append((nxt, [src, nxt]))
    seen: Set[str] = {src}
    while q:
        cur, path = q.popleft()
        if cur == dst and len(path) >= 3:
            return True, path
        if cur in seen:
            continue
        seen.add(cur)
        for nxt in out_map.get(cur) or []:
            if nxt == dst and len(path) >= 2:
                return True, [*path, dst]
            if nxt not in seen:
                q.append((nxt, [*path, nxt]))
    return False, []


def _analyze_spatial_edges(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: List[ExecutionTrace],
    exclude_nodes: Set[str],
) -> List[OptimizationCandidate]:
    candidates: List[OptimizationCandidate] = []
    nmap = graph.node_map()
    out_map: Dict[str, List[str]] = {n.node_id: [] for n in graph.nodes}
    in_preds: Dict[str, Set[str]] = {n.node_id: set() for n in graph.nodes}
    for e in graph.edges:
        if e.source_node in nmap and e.target_node in nmap and e.source_node != e.target_node:
            if e.target_node not in out_map[e.source_node]:
                out_map[e.source_node].append(e.target_node)
            in_preds[e.target_node].add(e.source_node)

    seen_edges: Set[Tuple[str, str]] = set()
    for e in graph.edges:
        src, dst = e.source_node, e.target_node
        if (src, dst) in seen_edges or e.conditional or src not in nmap or dst not in nmap or src == dst:
            continue
        seen_edges.add((src, dst))
        if src in exclude_nodes or dst in exclude_nodes or nmap[src].is_validation_gate:
            continue
        if len(in_preds.get(dst) or ()) < 2:
            continue

        alt_exists, alt_path = _alt_path_exists(out_map, src, dst)
        reason = ""
        if alt_exists:
            alt_fields: Set[str] = set()
            for hop in alt_path[1:]:
                alt_fields.update(nmap[hop].input_fields)
            for edge2 in graph.edges:
                if edge2.source_node in alt_path[:-1] and edge2.target_node in alt_path[1:]:
                    alt_fields.update(edge2.fields_consumed)
            req_e = set(e.fields_consumed)
            if (req_e and req_e <= alt_fields) or (not req_e and (len(alt_path) >= 3)):
                reason = f"transitive_shortcut:{'->'.join(alt_path)}"

        if not reason and not e.fields_consumed:
            other_preds = in_preds[dst] - {src}
            co_runs = 0
            overlaps: List[float] = []
            for tr in traces:
                by_n: Dict[str, SpanRecord] = {sp.node_id: sp for sp in tr.spans}
                if src not in by_n or dst not in by_n:
                    continue
                src_ids = _ident_set(by_n[src].output_payload) - {"true", "false", "none", "null"}
                if not src_ids:
                    continue
                co_runs += 1
                other_ids: Set[str] = set()
                for op in other_preds:
                    if op in by_n:
                        other_ids |= _ident_set(by_n[op].output_payload)
                dst_used = (_ident_set(by_n[dst].output_payload) | _ident_set(by_n[dst].tool_calls) | _ident_set(by_n[dst].input_payload)) - other_ids
                overlaps.append(len(src_ids & dst_used) / max(1, len(src_ids)))
            if co_runs >= 4 and max(overlaps, default=1.0) < 0.03:
                reason = f"zero_info_broadcast(co_runs={co_runs})"

        if not reason:
            continue

        dst_n = nmap[dst]
        ns_d = stats.node_stats.get(dst)
        ns_s = stats.node_stats.get(src)
        dst_pt = ns_d.mean_prompt_tokens if ns_d and ns_d.mean_prompt_tokens > 0 else float(max(150, dst_n.prompt.estimated_prompt_tokens or 200))
        dst_ct = ns_d.mean_completion_tokens if ns_d and ns_d.mean_completion_tokens > 0 else 80.0
        src_out = ns_s.mean_completion_tokens if ns_s and ns_s.mean_completion_tokens > 0 else 120.0
        saved_tok = min(int(dst_pt * 0.30), max(40, int(src_out)))
        cur_model = dst_n.model.model_id or "openai/gpt-oss-120b"
        base_1k = estimate_cost_usd(cur_model, int(dst_pt), int(dst_ct)) * 1000.0
        opt_1k = estimate_cost_usd(cur_model, int(max(10.0, dst_pt - saved_tok)), int(dst_ct)) * 1000.0
        sav_1k = round(max(0.0, base_1k - opt_1k), 6)
        if sav_1k <= 0.0:
            continue
        candidates.append(OptimizationCandidate(
            candidate_id=f"topo_edge_prune_{src}_to_{dst}",
            dimension="topology",
            title=f"Prune redundant spatial edge '{src}' -> '{dst}'",
            description=f"Edge '{src}' -> '{dst}' is redundant ({reason}); dropping it saves ~{saved_tok} prompt tokens/run on '{dst}'.",
            target_nodes=[src, dst],
            estimated_latency_reduction_pct=round(min(18.0, (saved_tok / max(1.0, dst_pt)) * 20.0), 2),
            estimated_token_reduction_pct=round((saved_tok / max(1.0, dst_pt + dst_ct)) * 100.0, 2),
            estimated_cost_reduction_pct=round(((base_1k - opt_1k) / base_1k) * 100.0, 2) if base_1k > 0 else 0.0,
            estimated_savings_usd_per_1k_runs=sav_1k,
            confidence=0.80,
            risk_level="medium",
            requires_shadow_validation=True,
            codemod_specs=[{"type": "prune_spatial_edge", "source_node": src, "target_node": dst, "source_file": dst_n.source_file}],
            evidence={"subtype": "agentprune_spatial_edge", "prune_reason": reason, "pruned_edge": {"source": src, "target": dst}, "tokens_saved_per_run": saved_tok},
        ))
    return candidates


def _analyze_temporal_rounds(graph: WorkflowGraph, traces: List[ExecutionTrace], exclude_nodes: Set[str]) -> List[OptimizationCandidate]:
    candidates: List[OptimizationCandidate] = []
    nmap = graph.node_map()
    by_node_traces: Dict[str, List[List[SpanRecord]]] = {}
    for tr in traces:
        grp: Dict[str, List[SpanRecord]] = {}
        for sp in tr.spans:
            grp.setdefault(sp.node_id, []).append(sp)
        for nid, sps in grp.items():
            if len(sps) >= 3 and nid not in exclude_nodes:
                by_node_traces.setdefault(nid, []).append(sorted(sps, key=lambda s: (s.attempt_index, s.start_time_ns)))

    for nid, runs in sorted(by_node_traces.items()):
        if len(runs) < 2 or nid not in nmap:
            continue
        node = nmap[nid]
        conv_rounds: List[int] = []
        obs_max = 0
        extra_costs: List[float] = []
        extra_toks: List[int] = []
        extra_lats: List[float] = []
        tot_lats: List[float] = []
        tot_toks: List[int] = []

        for sps in runs:
            obs_max = max(obs_max, len(sps))
            tot_lats.append(sum(max(1.0, s.latency_ms) for s in sps))
            tot_toks.append(sum(max(1, s.prompt_tokens + s.completion_tokens) for s in sps))
            r_conv = len(sps)
            for idx in range(len(sps) - 1, 0, -1):
                prev_o, cur_o = sps[idx - 1].output_payload, sps[idx].output_payload
                if prev_o is None or cur_o is None:
                    break
                eq = compute_tier1_equivalence(prev_o, cur_o)
                cos = compute_tier2_cosine(prev_o, cur_o)
                if eq["decision_flips"] == 0 and cos >= 0.96:
                    r_conv = idx
                else:
                    break
            conv_rounds.append(r_conv)
            if r_conv < len(sps):
                dropped = sps[r_conv:]
                extra_toks.append(sum(s.prompt_tokens + s.completion_tokens for s in dropped))
                extra_lats.append(sum(s.latency_ms for s in dropped))
                cur_m = node.model.model_id or "openai/gpt-oss-120b"
                extra_costs.append(sum(s.cost_usd if s.cost_usd > 0 else estimate_cost_usd(cur_m, s.prompt_tokens, s.completion_tokens) for s in dropped))

        rec_max = max(conv_rounds) if conv_rounds else obs_max
        if not (1 <= rec_max < obs_max) or not extra_toks:
            continue
        mean_extra_tok = int(sum(extra_toks) / len(extra_toks))
        mean_tot_tok = max(1.0, sum(tot_toks) / len(tot_toks))
        sav_1k = round((sum(extra_costs) / len(extra_costs)) * 1000.0, 6)
        lat_pct = round(min(65.0, ((sum(extra_lats) / len(extra_lats)) / max(1.0, sum(tot_lats) / len(tot_lats))) * 100.0), 2)
        if sav_1k <= 0.0 and mean_extra_tok <= 0:
            continue
        candidates.append(OptimizationCandidate(
            candidate_id=f"topo_round_cap_{nid}",
            dimension="topology",
            title=f"Cap converged rounds on '{nid}' at {rec_max} (was {obs_max})",
            description=f"Multi-round outputs on '{nid}' stabilize by round {rec_max} across {len(runs)} traces (cosine >= 0.96, 0 flips); pruning redundant late rounds saves ~{mean_extra_tok} tokens/run.",
            target_nodes=[nid],
            estimated_latency_reduction_pct=lat_pct,
            estimated_token_reduction_pct=round(min(70.0, (mean_extra_tok / mean_tot_tok) * 100.0), 2),
            estimated_cost_reduction_pct=round(min(70.0, (mean_extra_tok / mean_tot_tok) * 100.0), 2),
            estimated_savings_usd_per_1k_runs=sav_1k,
            confidence=0.83,
            risk_level="low",
            requires_shadow_validation=True,
            codemod_specs=[{"type": "prune_temporal_rounds", "node_id": nid, "max_rounds": rec_max, "observed_max_rounds": obs_max, "source_file": node.source_file}],
            evidence={"subtype": "agentprune_temporal_round", "recommended_max_rounds": rec_max, "observed_max_rounds": obs_max, "rounds_pruned": obs_max - rec_max, "traces_checked": len(runs)},
        ))
    return candidates


def analyze_agent_prune(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    exclude_nodes: Optional[Set[str]] = None,
) -> List[OptimizationCandidate]:
    """AgentPrune one-shot spatial redundant edge & temporal round early-exit pruning."""
    tr_list = list(traces or [])
    excl = set(exclude_nodes or set())
    return [
        *_analyze_spatial_edges(graph, stats, tr_list, excl),
        *_analyze_temporal_rounds(graph, tr_list, excl),
    ]
