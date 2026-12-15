"""
Engine 6: Recursive JSONPath Def-Use Projection & Large-Artifact Pointer Store.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Optional, Set

from awo.ir.models import ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.handoff_jsonpath import find_nested_prunable_paths, infer_consumed_jsonpaths
from awo.providers.base import estimate_cost_usd


class ArtifactStore:
    """In-memory / content-addressed pointer store replacing large inter-agent blobs."""

    def __init__(self) -> None:
        self._blobs: Dict[str, Any] = {}

    def put(self, payload: Any) -> str:
        raw = json.dumps(payload, sort_keys=True, default=str)
        digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:16]
        ref = f"artifact://sha256/{digest}"
        self._blobs[ref] = payload
        return ref

    def get(self, ref: str) -> Any:
        return self._blobs.get(ref)


def _reachable_downstream_inputs(
    graph: WorkflowGraph,
    start_node: str,
    traces: Optional[List[ExecutionTrace]] = None,
) -> Set[str]:
    nmap = graph.node_map()
    succs: Dict[str, List[str]] = {n.node_id: [] for n in graph.nodes}
    edge_consumed: Dict[str, List[str]] = {}
    for e in graph.edges:
        succs.setdefault(e.source_node, []).append(e.target_node)
        edge_consumed.setdefault(f"{e.source_node}->{e.target_node}", []).extend(e.fields_consumed)

    visited: Set[str] = set()
    stack = list(succs.get(start_node) or [])
    consumed: Set[str] = set()
    for tgt in stack:
        consumed.update(edge_consumed.get(f"{start_node}->{tgt}", []))

    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        n = nmap.get(cur)
        if n is not None:
            consumed.update(n.input_fields)
        for nxt in succs.get(cur) or []:
            if nxt not in visited:
                consumed.update(edge_consumed.get(f"{cur}->{nxt}", []))
                stack.append(nxt)
    for tr in (traces or []):
        if isinstance(tr.final_output, dict):
            consumed.update(str(k) for k in tr.final_output.keys())
        for sp in tr.spans:
            if sp.node_id in visited and isinstance(sp.input_payload, dict):
                consumed.update(str(k) for k in sp.input_payload.keys())
    return consumed


def analyze_data_handoffs(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: List[ExecutionTrace],
    *,
    artifact_byte_threshold: int = 2048,
) -> List[OptimizationCandidate]:
    """Propose JSONPath def-use pruning on unused fields and ArtifactStore offload on large blobs."""
    candidates: List[OptimizationCandidate] = []
    nmap = graph.node_map()

    # 1. Static Def-Use Field Projection across Producer -> Downstream Consumers
    for edge in graph.edges:
        prod = nmap.get(edge.source_node)
        cons = nmap.get(edge.target_node)
        if not prod or not cons or not prod.output_fields:
            continue

        needed = _reachable_downstream_inputs(graph, prod.node_id, traces)
        if not needed:
            continue
        pruned = [f for f in prod.output_fields if f not in needed]
        retained = [f for f in prod.output_fields if f in needed]
        if pruned and retained:
            ns = stats.node_stats.get(cons.node_id)
            cons_pt = ns.mean_prompt_tokens if ns and ns.mean_prompt_tokens > 0 else 400.0
            prune_ratio = min(0.55, len(pruned) / max(1, len(prod.output_fields)))
            tok_saved_est = max(20, int(cons_pt * prune_ratio * 0.45))

            cur_model = cons.model.model_id or "openai/gpt-oss-120b"
            base_1k = estimate_cost_usd(cur_model, int(cons_pt), 100) * 1000.0
            opt_1k = estimate_cost_usd(cur_model, int(max(10, cons_pt - tok_saved_est)), 100) * 1000.0
            sav_1k = round(max(0.0, base_1k - opt_1k), 6)

            candidates.append(
                OptimizationCandidate(
                    candidate_id=f"handoff_proj_{prod.node_id}_to_{cons.node_id}",
                    dimension="data_handoff",
                    title=f"Prune unused fields {pruned} on handoff '{prod.node_id}' -> '{cons.node_id}'",
                    description=(
                        f"Downstream nodes only reference {retained}; JSONPath projection drops {len(pruned)} unreferenced field(s) "
                        f"saving ~{tok_saved_est} prompt tokens per run."
                    ),
                    target_nodes=[prod.node_id, cons.node_id],
                    estimated_latency_reduction_pct=round(prune_ratio * 10.0, 2),
                    estimated_token_reduction_pct=round((tok_saved_est / max(1.0, cons_pt + 100.0)) * 100.0, 2),
                    estimated_cost_reduction_pct=round(((base_1k - opt_1k) / base_1k) * 100.0, 2) if base_1k > 0 else 0.0,
                    estimated_savings_usd_per_1k_runs=sav_1k,
                    confidence=0.88,
                    risk_level="low",
                    requires_shadow_validation=True,
                    codemod_specs=[
                        {
                            "type": "jsonpath_project",
                            "producer_node": prod.node_id,
                            "consumer_node": cons.node_id,
                            "retained_fields": retained,
                            "pruned_fields": pruned,
                            "source_file": cons.source_file,
                        }
                    ],
                    evidence={
                        "producer": prod.node_id,
                        "consumer": cons.node_id,
                        "retained_fields": retained,
                        "pruned_fields": pruned,
                        "estimated_tokens_saved": tok_saved_est,
                    },
                )
            )

    # 1b. Nested JSONPath Recursive Def-Use Projection inside Retained Structs / Arrays
    seen_nested_edges: Set[tuple[str, str]] = set()
    for edge in graph.edges:
        prod = nmap.get(edge.source_node)
        cons = nmap.get(edge.target_node)
        if not prod or not cons or (prod.node_id, cons.node_id) in seen_nested_edges or not traces:
            continue
        seen_nested_edges.add((prod.node_id, cons.node_id))
        needed = _reachable_downstream_inputs(graph, prod.node_id, traces)
        retained_top = [f for f in prod.output_fields if f in needed] if prod.output_fields else []
        if not retained_top:
            for tr in traces:
                for sp in tr.spans:
                    if sp.node_id == prod.node_id and isinstance(sp.output_payload, dict):
                        retained_top.extend(str(k) for k in sp.output_payload.keys() if not needed or str(k) in needed)
                        break
                if retained_top:
                    break
        if not retained_top:
            continue
        cons_paths, cons_leaves = infer_consumed_jsonpaths(graph, prod.node_id, traces)
        ret_jp, prn_jp, prn_bytes = find_nested_prunable_paths(prod.node_id, list(dict.fromkeys(retained_top)), traces, cons_paths, cons_leaves)
        if not prn_jp or prn_bytes <= 0:
            continue
        tok_saved_n = max(60, prn_bytes // 4)
        ns = stats.node_stats.get(cons.node_id)
        cons_pt = max(float(tok_saved_n + 60), ns.mean_prompt_tokens if ns and ns.mean_prompt_tokens > 0 else float(tok_saved_n + 200))
        cur_model = cons.model.model_id or "openai/gpt-oss-120b"
        base_1k = estimate_cost_usd(cur_model, int(cons_pt), 100) * 1000.0
        opt_1k = estimate_cost_usd(cur_model, int(max(10.0, cons_pt - tok_saved_n)), 100) * 1000.0
        sav_1k = round(max(0.0, base_1k - opt_1k), 6)
        candidates.append(
            OptimizationCandidate(
                candidate_id=f"handoff_nested_{prod.node_id}_to_{cons.node_id}",
                dimension="data_handoff",
                title=f"Prune nested sub-paths ({len(prn_jp)}) on '{prod.node_id}' -> '{cons.node_id}'",
                description=(
                    f"Recursive nested JSONPath projection removes unused sub-fields {prn_jp[:4]} "
                    f"({prn_bytes}B avg, ~{tok_saved_n} tokens/run) while retaining {ret_jp[:4]}."
                ),
                target_nodes=[prod.node_id, cons.node_id],
                estimated_latency_reduction_pct=round(min(25.0, (tok_saved_n / max(1.0, cons_pt)) * 18.0), 2),
                estimated_token_reduction_pct=round((tok_saved_n / max(1.0, cons_pt + 100.0)) * 100.0, 2),
                estimated_cost_reduction_pct=round(((base_1k - opt_1k) / base_1k) * 100.0, 2) if base_1k > 0 else 0.0,
                estimated_savings_usd_per_1k_runs=sav_1k,
                confidence=0.86,
                risk_level="low",
                requires_shadow_validation=True,
                codemod_specs=[{
                    "type": "jsonpath_nested_project",
                    "producer_node": prod.node_id,
                    "consumer_node": cons.node_id,
                    "retained_jsonpaths": ret_jp,
                    "pruned_jsonpaths": prn_jp,
                    "source_file": cons.source_file,
                }],
                evidence={
                    "subtype": "jsonpath_nested_project",
                    "producer": prod.node_id,
                    "consumer": cons.node_id,
                    "retained_jsonpaths": ret_jp,
                    "pruned_jsonpaths": prn_jp,
                    "pruned_bytes": prn_bytes,
                    "estimated_tokens_saved": tok_saved_n,
                },
            )
        )

    # 2. Large-Blob ArtifactStore Substitution from Runtime Payloads
    oversized_by_node: Dict[str, int] = {}
    oversized_fields_by_node: Dict[str, Set[str]] = {}
    for tr in traces:
        for sp in tr.spans:
            if not isinstance(sp.output_payload, dict):
                continue
            for k, v in sp.output_payload.items():
                sz = len(json.dumps(v, default=str).encode("utf-8"))
                if sz >= artifact_byte_threshold:
                    oversized_by_node[sp.node_id] = max(oversized_by_node.get(sp.node_id, 0), sz)
                    oversized_fields_by_node.setdefault(sp.node_id, set()).add(str(k))

    for nid, max_bytes in oversized_by_node.items():
        saved_toks = max(200, (max_bytes - 96) // 4)
        node_obj = nmap.get(nid)
        cur_model = node_obj.model.model_id if node_obj else "openai/gpt-oss-120b"
        base_1k = estimate_cost_usd(cur_model, saved_toks + 200, 100) * 1000.0
        opt_1k = estimate_cost_usd(cur_model, 224, 100) * 1000.0
        sav_1k = round(max(0.0, base_1k - opt_1k), 6)
        needed_dn = _reachable_downstream_inputs(graph, nid, traces)
        active_fields = sorted(oversized_fields_by_node.get(nid, set()) & needed_dn)
        is_active = bool(active_fields)
        candidates.append(
            OptimizationCandidate(
                candidate_id=f"handoff_artifact_{nid}",
                dimension="data_handoff",
                title=f"Offload large payload ({max_bytes}B) on '{nid}' to ArtifactStore pointer",
                description=(
                    f"Runtime trace spans show payloads reaching {max_bytes} bytes; replacing raw blob propagation "
                    "with `artifact://sha256/...` handle prevents quadratic context bloat downstream"
                    + (f" (wire `read_artifact_slice` for {active_fields})." if is_active else ".")
                ),
                target_nodes=[nid],
                estimated_latency_reduction_pct=12.0,
                estimated_token_reduction_pct=round(min(70.0, (saved_toks / (saved_toks + 300.0)) * 100.0), 2),
                estimated_cost_reduction_pct=round(((base_1k - opt_1k) / base_1k) * 100.0, 2) if base_1k > 0 else 0.0,
                estimated_savings_usd_per_1k_runs=sav_1k,
                confidence=0.78 if is_active else 0.85,
                risk_level="medium" if is_active else "low",
                requires_shadow_validation=is_active,
                codemod_specs=[{
                    "type": "artifact_store_offload",
                    "node_id": nid,
                    "threshold_bytes": artifact_byte_threshold,
                    "active_consumer_fields": active_fields,
                }],
                evidence={
                    "max_payload_bytes": max_bytes,
                    "estimated_tokens_saved": saved_toks,
                    "active_consumer_fields": active_fields,
                },
            )
        )

    return candidates
