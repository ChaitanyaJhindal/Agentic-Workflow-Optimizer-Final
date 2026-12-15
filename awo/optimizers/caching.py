"""
Engine 1: Prefix-Cache Stability Analyzer & Semantic-Cluster Cache Hit Simulator.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from awo.evaluation.equivalence import clopper_pearson_upper_error, compute_tier1_equivalence, compute_tier2_cosine
from awo.ir.models import ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.providers.base import estimate_cost_usd
from awo.providers.cache import _entity_signature, dynamic_user_text

_VOLATILE_EARLY_RE = re.compile(
    r"\{?(?:timestamp|current_time|now|date|today|request_id|trace_id|uuid|run_id)\}?",
    re.IGNORECASE,
)
_VCACHE_GRID: Tuple[float, ...] = (0.80, 0.84, 0.88, 0.90, 0.92, 0.95, 0.97, 0.99)


def calibrate_vcache_threshold(
    texts: Sequence[str],
    entity_sigs: Sequence[Tuple[Tuple[str, ...], Tuple[str, ...]]],
    outputs: Optional[Sequence[Any]] = None,
    *,
    default_threshold: float = 0.88,
    max_error_rate: float = 0.05,
) -> Dict[str, Any]:
    """
    vCache (Schroeder et al., MLSys 2025) causal threshold sweep with entity-signature locking
    and exact Clopper-Pearson upper error certification. Drops cleanly to `exact_only` (1.0)
    if all semantic thresholds produce decision/semantic false hits.
    """
    n = len(texts)
    if n < 2:
        return {
            "selected_threshold": 1.0, "cache_mode": "exact_only", "exact_hits": 0,
            "total_hits": 0, "semantic_only_hits": 0, "false_hits_observed": 0,
            "clopper_pearson_upper_error": 0.0, "vcache_certified": False,
            "requires_shadow_validation": False, "sweep_summary": [],
        }

    hashes = [hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts]
    seen_h: set[str] = {hashes[0]}
    exact_mask = [False] * n
    for i in range(1, n):
        if hashes[i] in seen_h:
            exact_mask[i] = True
        seen_h.add(hashes[i])
    exact_hits = sum(exact_mask)

    try:
        mat = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit_transform(list(texts))
        sim = cosine_similarity(mat)
    except ValueError:
        sim = None

    has_outputs = bool(outputs is not None and len(outputs) == n and any(o is not None for o in outputs))
    grid = _VCACHE_GRID if default_threshold in _VCACHE_GRID else tuple(sorted(set(_VCACHE_GRID) | {round(float(default_threshold), 3)}))
    rows: List[Dict[str, Any]] = []

    for tau in grid:
        sem_only = 0
        false_hits = 0
        if sim is not None:
            for i in range(1, n):
                if exact_mask[i]:
                    continue
                best_j = -1
                best_s = -1.0
                for j in range(i):
                    if entity_sigs[j] == entity_sigs[i] and float(sim[i, j]) >= tau and float(sim[i, j]) > best_s:
                        best_s = float(sim[i, j])
                        best_j = j
                if best_j >= 0:
                    sem_only += 1
                    if has_outputs and outputs is not None and outputs[i] is not None and outputs[best_j] is not None:
                        eq = compute_tier1_equivalence(outputs[best_j], outputs[i])
                        cos_o = compute_tier2_cosine(outputs[best_j], outputs[i])
                        if eq["decision_flips"] > 0 or eq["score"] < 0.80 or cos_o < 0.75:
                            false_hits += 1
        upper_err = (
            clopper_pearson_upper_error(false_hits, sem_only)
            if (has_outputs and sem_only > 0)
            else (0.0 if not has_outputs else 1.0)
        )
        rows.append({
            "threshold": float(tau),
            "semantic_only_hits": sem_only,
            "total_hits": exact_hits + sem_only,
            "false_hits": false_hits,
            "upper_error_bound": round(float(upper_err), 4),
        })

    if not has_outputs:
        picked = next((r for r in rows if abs(r["threshold"] - default_threshold) < 1e-6), rows[len(rows) // 2])
        mode = "exact_and_semantic" if picked["semantic_only_hits"] > 0 else "exact_only"
        return {
            "selected_threshold": picked["threshold"] if mode == "exact_and_semantic" else 1.0,
            "cache_mode": mode, "exact_hits": exact_hits,
            "total_hits": picked["total_hits"] if mode == "exact_and_semantic" else exact_hits,
            "semantic_only_hits": picked["semantic_only_hits"] if mode == "exact_and_semantic" else 0,
            "false_hits_observed": 0, "clopper_pearson_upper_error": 0.0,
            "vcache_certified": False, "requires_shadow_validation": False,
            "sweep_summary": rows,
        }

    zero_err = [r for r in rows if r["false_hits"] == 0 and r["semantic_only_hits"] > 0]
    certified = [r for r in zero_err if r["upper_error_bound"] <= max_error_rate]
    if certified:
        pick = min(certified, key=lambda r: r["threshold"])
        return {
            "selected_threshold": pick["threshold"], "cache_mode": "exact_and_semantic",
            "exact_hits": exact_hits, "total_hits": pick["total_hits"],
            "semantic_only_hits": pick["semantic_only_hits"], "false_hits_observed": 0,
            "clopper_pearson_upper_error": pick["upper_error_bound"],
            "vcache_certified": True, "requires_shadow_validation": False, "sweep_summary": rows,
        }
    ge_def = [r for r in zero_err if r["threshold"] >= default_threshold - 1e-9]
    if ge_def or zero_err:
        pick = min(ge_def or zero_err, key=lambda r: r["threshold"])
        return {
            "selected_threshold": pick["threshold"], "cache_mode": "exact_and_semantic",
            "exact_hits": exact_hits, "total_hits": pick["total_hits"],
            "semantic_only_hits": pick["semantic_only_hits"], "false_hits_observed": 0,
            "clopper_pearson_upper_error": pick["upper_error_bound"],
            "vcache_certified": False, "requires_shadow_validation": True, "sweep_summary": rows,
        }
    return {
        "selected_threshold": 1.0, "cache_mode": "exact_only",
        "exact_hits": exact_hits, "total_hits": exact_hits, "semantic_only_hits": 0,
        "false_hits_observed": 0, "clopper_pearson_upper_error": 0.0,
        "vcache_certified": exact_hits > 0, "requires_shadow_validation": False,
        "sweep_summary": rows,
    }


def analyze_caching_opportunities(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: List[ExecutionTrace],
    *,
    provider: str = "groq",
    semantic_threshold: float = 0.88,
    max_error_rate: float = 0.05,
) -> List[OptimizationCandidate]:
    """Identify KV prefix-caching opportunities and run adaptive vCache threshold sweep."""
    candidates: List[OptimizationCandidate] = []
    node_stats = stats.node_stats

    # 1. Static vs Dynamic Prompt Prefix Alignment (KV Cache Optimization)
    for node in graph.nodes:
        sys_p = node.prompt.system_prompt or ""
        if len(sys_p) < 120:
            continue
        early_slice = sys_p[: min(300, len(sys_p))]
        volatile_match = _VOLATILE_EARLY_RE.search(early_slice)
        ns = node_stats.get(node.node_id)
        mean_pt = ns.mean_prompt_tokens if ns else max(100.0, float(node.prompt.estimated_prompt_tokens))
        cur_model = node.model.model_id or "openai/gpt-oss-120b"

        if volatile_match or (ns and ns.prefix_cacheable_ratio < 0.45):
            # Reordering volatile slots after the static block enables ~50% cached input discount
            new_ratio = 0.70
            cur_ratio = ns.prefix_cacheable_ratio if ns else 0.15
            gain_ratio = max(0.0, new_ratio - cur_ratio)
            base_cost_1k = estimate_cost_usd(cur_model, int(mean_pt), 100) * 1000.0
            opt_cost_1k = estimate_cost_usd(
                cur_model,
                int(mean_pt),
                100,
                cached_tokens=int(mean_pt * gain_ratio),
            ) * 1000.0
            sav_1k = round(max(0.0, base_cost_1k - opt_cost_1k), 6)
            candidates.append(
                OptimizationCandidate(
                    candidate_id=f"cache_prefix_{node.node_id}",
                    dimension="caching",
                    title=f"Stabilize KV prefix & add cache boundary for '{node.node_id}'",
                    description=(
                        f"Detected volatile prefix slot ({volatile_match.group(0) if volatile_match else 'low static prefix'}) "
                        f"breaking KV-cache hits. Move dynamic fields to tail user message"
                        + (" and attach ephemeral cache_control." if provider == "openrouter" else ".")
                    ),
                    target_nodes=[node.node_id],
                    estimated_latency_reduction_pct=round(gain_ratio * 22.0, 2),
                    estimated_token_reduction_pct=0.0,
                    estimated_cost_reduction_pct=round((sav_1k / base_cost_1k) * 100.0, 2) if base_cost_1k > 0 else 0.0,
                    estimated_savings_usd_per_1k_runs=sav_1k,
                    confidence=0.84,
                    risk_level="low",
                    requires_shadow_validation=False,
                    codemod_specs=[
                        {
                            "type": "prefix_canonicalize",
                            "node_id": node.node_id,
                            "source_file": node.source_file,
                            "enable_cache_control": provider == "openrouter",
                        }
                    ],
                    evidence={
                        "volatile_marker": volatile_match.group(0) if volatile_match else None,
                        "current_prefix_ratio": cur_ratio,
                        "projected_prefix_ratio": new_ratio,
                    },
                )
            )

    # 2. Historical Trace Adaptive vCache Sweep (Entity-Signature Locked + Error Bounded)
    records_by_node: Dict[str, List[Tuple[str, Tuple[Tuple[str, ...], Tuple[str, ...]], Any]]] = {}
    for tr in traces:
        for sp in tr.spans:
            if sp.messages:
                txt = dynamic_user_text(sp.messages)
            else:
                txt = (sp.prompt_text or (str(sp.input_payload) if sp.input_payload else "")).strip()
            if txt:
                records_by_node.setdefault(sp.node_id, []).append((txt, _entity_signature(txt), sp.output_payload))

    nmap = graph.node_map()
    for nid, recs in records_by_node.items():
        if len(recs) < 4:
            continue
        texts = [r[0] for r in recs]
        sigs = [r[1] for r in recs]
        outs = [r[2] for r in recs]
        cal = calibrate_vcache_threshold(
            texts, sigs, outs, default_threshold=semantic_threshold, max_error_rate=max_error_rate,
        )
        exact_hits = int(cal["exact_hits"])
        sem_hits = int(cal["total_hits"])
        chosen_tau = float(cal["selected_threshold"])
        hit_rate = sem_hits / len(texts)
        if hit_rate < 0.08:
            continue

        ns = node_stats.get(nid)
        node_obj = nmap.get(nid)
        mean_tok = ns.mean_total_tokens if ns and ns.mean_total_tokens > 0 else 400.0
        mean_cost = ns.mean_cost_usd if ns and ns.mean_cost_usd > 0 else estimate_cost_usd(
            node_obj.model.model_id if node_obj else "openai/gpt-oss-120b",
            int(mean_tok * 0.7),
            int(mean_tok * 0.3),
        )
        sav_1k = round(mean_cost * hit_rate * 1000.0, 6)
        cert_tag = "certified" if cal["vcache_certified"] else cal["cache_mode"]
        candidates.append(
            OptimizationCandidate(
                candidate_id=f"cache_semantic_{nid}",
                dimension="caching",
                title=f"Enable Two-Tier {cal['cache_mode']} Cache on '{nid}' ({hit_rate * 100:.1f}% simulated hit rate)",
                description=(
                    f"Adaptive causal sweep over {len(texts)} historical calls finds {sem_hits} hits "
                    f"({exact_hits} exact, {sem_hits - exact_hits} semantic at threshold {chosen_tau:.2f}, {cert_tag})."
                ),
                target_nodes=[nid],
                estimated_latency_reduction_pct=round(hit_rate * 92.0, 2),
                estimated_token_reduction_pct=round(hit_rate * 100.0, 2),
                estimated_cost_reduction_pct=round(hit_rate * 100.0, 2),
                estimated_savings_usd_per_1k_runs=sav_1k,
                confidence=round(min(0.95, (0.78 if cal["vcache_certified"] else 0.70) + hit_rate * 0.20), 3),
                risk_level="low",
                requires_shadow_validation=bool(cal["requires_shadow_validation"]),
                codemod_specs=[
                    {
                        "type": "enable_semantic_cache",
                        "node_id": nid,
                        "semantic_threshold": chosen_tau,
                        "cache_mode": cal["cache_mode"],
                        "source_file": node_obj.source_file if node_obj else "",
                    }
                ],
                evidence={
                    "samples_evaluated": len(texts),
                    "exact_hits": exact_hits,
                    "semantic_hits": sem_hits,
                    "semantic_only_hits": cal["semantic_only_hits"],
                    "simulated_hit_rate": round(hit_rate, 4),
                    "selected_threshold": chosen_tau,
                    "cache_mode": cal["cache_mode"],
                    "vcache_certified": cal["vcache_certified"],
                    "false_hits_observed": cal["false_hits_observed"],
                    "clopper_pearson_upper_error": cal["clopper_pearson_upper_error"],
                    "sweep_summary": cal["sweep_summary"],
                },
            )
        )

    return candidates
