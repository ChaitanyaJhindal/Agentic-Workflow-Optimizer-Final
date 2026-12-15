"""
IP-Safe MCP Directives & Forensic Hydration for Engine 3 Parallelism (`<= 350L`).
Translates all parallelization subtypes into neutral sandbox instructions with zero
proprietary algorithm/formula terms.
"""

from __future__ import annotations

from typing import Any, Dict

from awo.ir.models import OptimizationCandidate, WorkflowGraph
from awo.mcp.loop_models import TelemetrySubmission

PARALLEL_SPEC_TYPES = frozenset({
    "parallelize_wave",
    "parallelize_loop_bounded",
    "parallelize_adjacent_io",
    "background_offload_response",
    "flatten_nested_pool",
    "speculative_readonly_overlap",
})


def translate_parallel_candidate_to_directive(
    cand: OptimizationCandidate,
    base: Dict[str, Any],
) -> Dict[str, Any]:
    """Translate any parallelization candidate into neutral client-sandbox edit instructions."""
    specs = [dict(s) for s in (cand.codemod_specs or []) if isinstance(s, dict)]
    first = specs[0] if specs else {}
    stype = str(first.get("type") or cand.dimension)
    warns = list((cand.evidence or {}).get("safety_warnings") or [])
    cap = int(first.get("bounded_max_concurrency") or (cand.evidence or {}).get("bounded_concurrency") or 5)
    warmup_hint = " Warm shared static prompt prefix once before parallel fan-out if cold-cache warnings apply." if any("kv_cold_start" in str(w) for w in warns) else ""

    if stype == "parallelize_loop_bounded":
        base.update({
            "action_type": "bound_loop_concurrency",
            "bounded_concurrency": cap,
            "instruction": (
                f"Convert sequential iteration calls inside {cand.target_nodes} into bounded concurrent batches "
                f"(e.g., asyncio.Semaphore({cap}) with TaskGroup/gather or chunked Promise.all) preserving per-item result order."
            ),
        })
    elif stype == "parallelize_adjacent_io":
        calls = list(first.get("call_names") or [])
        base.update({
            "action_type": "parallelize_adjacent_calls",
            "bounded_concurrency": cap,
            "instruction": (
                f"Execute consecutive independent I/O calls {calls} inside {cand.target_nodes} concurrently "
                "(e.g., asyncio.gather / Promise.all) and await them together before downstream joins."
            ),
        })
    elif stype == "background_offload_response":
        calls = list(first.get("call_names") or [])
        base.update({
            "action_type": "offload_nonblocking_after_response",
            "instruction": (
                f"Move trailing non-blocking logging/metrics calls {calls} on {cand.target_nodes} off the synchronous response path "
                "using BackgroundTasks or background task scheduling so user output returns immediately."
            ),
        })
    elif stype == "flatten_nested_pool":
        base.update({
            "action_type": "flatten_nested_concurrency",
            "bounded_concurrency": cap,
            "instruction": (
                f"Replace nested ThreadPoolExecutor/ProcessPoolExecutor calls inside {cand.target_nodes} "
                f"with a single shared asyncio.Semaphore({cap}) async helper to avoid thread contention."
            ),
        })
    elif stype == "speculative_readonly_overlap":
        gate_id = first.get("gate_node_id") or (cand.target_nodes[0] if cand.target_nodes else "")
        tgt_id = first.get("target_node_id") or (cand.target_nodes[1] if len(cand.target_nodes) > 1 else "")
        base.update({
            "action_type": "overlap_read_only_branch",
            "gate_node_id": gate_id,
            "target_node_id": tgt_id,
            "instruction": (
                f"Launch read-only step '{tgt_id}' in isolated temporary scratch state concurrently while guard '{gate_id}' executes; "
                "commit its output only if the guard approves and discard/cancel immediately on rejection."
            ),
        })
    else:
        nodes = list(first.get("nodes") or cand.target_nodes)
        base.update({
            "action_type": "execute_steps_concurrently",
            "concurrent_nodes": nodes,
            "bounded_concurrency": cap,
            "instruction": (
                f"Execute independent steps {nodes} concurrently (e.g., asyncio.gather / Promise.all capped at {cap}) "
                f"and await them at their join point.{warmup_hint}"
            ),
        })
    return base


def hydrate_parallel_forensics(
    telemetry: TelemetrySubmission,
    graph: WorkflowGraph,
) -> None:
    """Attach neutral local pass-rate, per-pair overlaps, and interval-overlap summaries onto `parallel_forensics`."""
    nmap = graph.node_map()
    global_cf = telemetry.context_forensics or {}
    global_ov = global_cf.get("telemetry_overlap_ratio")
    global_pairs = global_cf.get("pair_overlaps") or {}
    for nt in telemetry.nodes:
        if nt.node_id not in nmap:
            continue
        cf = nt.context_forensics or {}
        pf = nmap[nt.node_id].metadata.setdefault("parallel_forensics", {})
        if cf.get("total_count"):
            pf["total_count"] = int(cf["total_count"])
            pf["pass_count"] = int(cf.get("pass_count") or 0)
        ov = cf.get("telemetry_overlap_ratio", global_ov)
        if ov is not None:
            pf["telemetry_overlap_ratio"] = float(ov)
        if isinstance(global_pairs, dict) and global_pairs:
            pf["pair_overlaps"] = dict(global_pairs)
