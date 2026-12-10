"""
Engine 1: Prefix-Cache Stability Analyzer & Semantic-Cluster Cache Hit Simulator.
"""

from __future__ import annotations

import hashlib
import re
from typing import Dict, List

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from awo.ir.models import ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.providers.base import estimate_cost_usd

_VOLATILE_EARLY_RE = re.compile(
    r"\{?(?:timestamp|current_time|now|date|today|request_id|trace_id|uuid|run_id)\}?",
    re.IGNORECASE,
)


def analyze_caching_opportunities(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: List[ExecutionTrace],
    *,
    provider: str = "groq",
    semantic_threshold: float = 0.88,
) -> List[OptimizationCandidate]:
    """Identify KV prefix-caching opportunities and simulate semantic cache hit savings."""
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

    # 2. Historical Trace Semantic & Exact Cache Hit Simulation
    prompts_by_node: Dict[str, List[str]] = {}
    for tr in traces:
        for sp in tr.spans:
            txt = sp.prompt_text or (str(sp.input_payload) if sp.input_payload else "")
            if txt.strip():
                prompts_by_node.setdefault(sp.node_id, []).append(txt.strip())

    nmap = graph.node_map()
    for nid, texts in prompts_by_node.items():
        if len(texts) < 4:
            continue
        exact_hits = len(texts) - len(set(hashlib.sha256(t.encode("utf-8")).hexdigest() for t in texts))
        sem_hits = exact_hits
        try:
            vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            mat = vec.fit_transform(texts)
            sim = cosine_similarity(mat)
            # Greedy causal check: count query i>0 matching any prior j<i >= threshold
            cached_flags = 0
            for i in range(1, len(texts)):
                if float(np.max(sim[i, :i])) >= semantic_threshold:
                    cached_flags += 1
            sem_hits = max(exact_hits, cached_flags)
        except ValueError:
            pass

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
        candidates.append(
            OptimizationCandidate(
                candidate_id=f"cache_semantic_{nid}",
                dimension="caching",
                title=f"Enable Two-Tier Exact+Semantic Cache on '{nid}' ({hit_rate * 100:.1f}% simulated hit rate)",
                description=(
                    f"Simulated causal cache over {len(texts)} historical calls finds {sem_hits} hits "
                    f"({exact_hits} exact, {sem_hits - exact_hits} semantic at threshold {semantic_threshold:.2f})."
                ),
                target_nodes=[nid],
                estimated_latency_reduction_pct=round(hit_rate * 92.0, 2),
                estimated_token_reduction_pct=round(hit_rate * 100.0, 2),
                estimated_cost_reduction_pct=round(hit_rate * 100.0, 2),
                estimated_savings_usd_per_1k_runs=sav_1k,
                confidence=round(min(0.95, 0.70 + hit_rate * 0.25), 3),
                risk_level="low",
                requires_shadow_validation=False,
                codemod_specs=[
                    {
                        "type": "enable_semantic_cache",
                        "node_id": nid,
                        "semantic_threshold": semantic_threshold,
                        "source_file": node_obj.source_file if node_obj else "",
                    }
                ],
                evidence={
                    "samples_evaluated": len(texts),
                    "exact_hits": exact_hits,
                    "semantic_hits": sem_hits,
                    "simulated_hit_rate": round(hit_rate, 4),
                },
            )
        )

    return candidates
