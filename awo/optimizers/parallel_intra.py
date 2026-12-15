"""
Engine 3 Intra-Node Concurrency Candidate Builder (`<= 350L`, PopPy / Teola Style).
Transforms single-agent loop, adjacent-IO, post-response offload, and nested pool findings
into bounded OptimizationCandidates with mandatory 4-Tier validation.
"""

from __future__ import annotations

from typing import Dict, List

from awo.ir.models import OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.ir.parallel_models import IntraNodeParallelOpportunity, ParallelismDiagnostics
from awo.optimizers.parallel_cpm import evaluate_rate_limit_and_kv_guard
from awo.optimizers.parallel_graph import resolve_node_purity_status


def build_intra_node_candidates(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    lat_map: Dict[str, float],
    baseline_cpm_ms: float,
    diagnostics: ParallelismDiagnostics,
    *,
    max_concurrency: int = 5,
) -> List[OptimizationCandidate]:
    """Convert intra-node PopPy/Teola findings into bounded-concurrency OptimizationCandidates."""
    candidates: List[OptimizationCandidate] = []
    spec_type_map = {
        "sequential_for_loop": "parallelize_loop_bounded",
        "adjacent_independent_io": "parallelize_adjacent_io",
        "background_offload": "background_offload_response",
        "nested_pool_explosion": "flatten_nested_pool",
    }
    for n in graph.nodes:
        raw_list = (n.metadata.get("parallel_forensics") or {}).get("intra_node") or []
        for raw in raw_list:
            ptype = str(raw.get("pattern_type") or "")
            if ptype not in spec_type_map:
                continue
            node_lat = lat_map.get(n.node_id, 500.0)
            est_ms = min(node_lat * 0.85, float(raw.get("estimated_saved_ms") or 250.0))
            lat_pct = round(max(5.0, (est_ms / max(1.0, baseline_cpm_ms)) * 100.0), 2)
            cid = str(raw.get("finding_id") or f"intra_{n.node_id}_{ptype}")
            rl_warn = evaluate_rate_limit_and_kv_guard(
                cid, [n], stats, max_concurrency=max_concurrency,
                fan_out_override=max_concurrency if ptype == "sequential_for_loop" else len(raw.get("call_names") or [1, 2]),
            )
            diagnostics.rate_limit_warnings.append(rl_warn)
            if "kv_cold_start_risk" in rl_warn.warning:
                diagnostics.kv_cold_start_warnings.append(rl_warn.warning)
            risk = "medium" if (ptype == "nested_pool_explosion" or rl_warn.escalated_risk) else "low"
            cap_val = min(int(raw.get("bounded_max_concurrency") or max_concurrency), 8)
            diagnostics.intra_node_findings.append(
                IntraNodeParallelOpportunity(
                    finding_id=cid,
                    node_id=n.node_id,
                    pattern_type=ptype,  # type: ignore[arg-type]
                    source_file=str(raw.get("source_file") or n.source_file),
                    start_line=int(raw.get("start_line") or n.start_line),
                    end_line=int(raw.get("end_line") or n.end_line),
                    call_names=list(raw.get("call_names") or []),
                    loop_var=str(raw.get("loop_var") or ""),
                    iterable_expr=str(raw.get("iterable_expr") or ""),
                    bounded_max_concurrency=cap_val,
                    estimated_saved_ms=round(est_ms, 2),
                    confidence=float(raw.get("confidence") or 0.82),
                    rationale=str(raw.get("rationale") or ""),
                )
            )
            candidates.append(
                OptimizationCandidate(
                    candidate_id=cid,
                    dimension="parallelization",
                    title=f"Intra-node {ptype.replace('_', ' ')} on '{n.node_id}'",
                    description=str(raw.get("rationale") or ""),
                    target_nodes=[n.node_id],
                    estimated_latency_reduction_pct=lat_pct,
                    estimated_token_reduction_pct=0.0,
                    estimated_cost_reduction_pct=0.0,
                    estimated_savings_usd_per_1k_runs=0.0,
                    confidence=float(raw.get("confidence") or 0.82),
                    risk_level=risk,  # type: ignore[arg-type]
                    requires_shadow_validation=True,
                    codemod_specs=[{
                        "type": spec_type_map[ptype],
                        "node_id": n.node_id,
                        "source_file": str(raw.get("source_file") or n.source_file),
                        "bounded_max_concurrency": min(int(raw.get("bounded_max_concurrency") or max_concurrency), 8),
                        "call_names": list(raw.get("call_names") or []),
                        "start_line": int(raw.get("start_line") or n.start_line),
                    }],
                    evidence={
                        "subtype": ptype,
                        "call_names": list(raw.get("call_names") or []),
                        "bounded_concurrency": rl_warn.bounded_concurrency,
                        "safety_warnings": [rl_warn.warning] if rl_warn.warning else [],
                        "purity_verified": resolve_node_purity_status(n) == "verified_pure",
                    },
                )
            )
    return candidates
