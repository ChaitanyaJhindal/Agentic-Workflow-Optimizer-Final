"""
Engine 5: Topology Optimization — Pass-Through Pruning, Rule-to-Code Compilation,
and DP Adjacent-Chain Consolidation with Context-Window & Validation-Gate Guardrails.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional

from awo.ir.models import AgentNode, ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.agent_prune import analyze_agent_prune
from awo.optimizers.parallel_graph import resolve_node_purity_status
from awo.providers.base import MODEL_PRICING_CATALOG, estimate_cost_usd

_RULE_HINTS = re.compile(
    r"\b(?:if\s+\w+\s*[<>]=?|exact\s+arithmetic|arithmetic\s+formula|regex|lookup\s+table|exact\s+match|rule-based)\b",
    re.IGNORECASE,
)
_PASSTHROUGH_HINTS = re.compile(
    r"\b(format\s+only|pass\s+through|reformat|wrap\s+in\s+json|echo|forward\s+the)\b",
    re.IGNORECASE,
)


def _node_tokens(node: AgentNode, stats: WorkflowStats) -> tuple[float, float]:
    ns = stats.node_stats.get(node.node_id)
    if ns and ns.mean_total_tokens > 0:
        return ns.mean_prompt_tokens, ns.mean_completion_tokens
    return float(max(120, node.prompt.estimated_prompt_tokens or 150)), 80.0


def analyze_topology(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    max_context_fraction: float = 0.65,
) -> List[OptimizationCandidate]:
    """Identify deterministic compilations, pass-through prunes, AgentPrune, and safe DP consolidations."""
    candidates: List[OptimizationCandidate] = []
    nmap = graph.node_map()

    # Track outgoing & incoming unconditional data_flow adjacency only
    out_edges: Dict[str, List[str]] = {n.node_id: [] for n in graph.nodes}
    in_edges: Dict[str, List[str]] = {n.node_id: [] for n in graph.nodes}
    for e in graph.edges:
        if e.edge_kind == "data_flow" and not e.conditional and e.source_node in nmap and e.target_node in nmap and e.source_node != e.target_node:
            if e.target_node not in out_edges[e.source_node]:
                out_edges[e.source_node].append(e.target_node)
            if e.source_node not in in_edges[e.target_node]:
                in_edges[e.target_node].append(e.source_node)

    already_targeted: set[str] = set()

    # 1. Deterministic Rule-to-Code Compilation & Pass-Through Pruning
    for node in graph.nodes:
        if node.kind == "deterministic":
            continue
        p_tok, c_tok = _node_tokens(node, stats)
        ns = stats.node_stats.get(node.node_id)
        sys_txt = f"{node.label} {node.prompt.system_prompt} {node.prompt.goal or ''}"
        cur_model = node.model.model_id or "openai/gpt-oss-120b"
        base_1k = estimate_cost_usd(cur_model, int(p_tok), int(c_tok)) * 1000.0

        uniq_p = getattr(ns, "unique_prompt_count", None) if ns is not None else None
        stat_det = (
            ns is not None
            and ns.call_count >= 15
            and (uniq_p is None or uniq_p == 0 or uniq_p >= 10)
            and ns.output_determinism_score >= 0.90
            and c_tok <= 80
        )
        can_compile = (not node.is_validation_gate) and len(node.tools) == 0
        is_rule_candidate = can_compile and (bool(_RULE_HINTS.search(sys_txt)) or stat_det)
        is_passthrough = can_compile and bool(_PASSTHROUGH_HINTS.search(sys_txt)) and p_tok <= 200 and c_tok <= 120

        if is_rule_candidate:
            already_targeted.add(node.node_id)
            candidates.append(
                OptimizationCandidate(
                    candidate_id=f"topo_rule_{node.node_id}",
                    dimension="topology",
                    title=f"Compile deterministic rule node '{node.node_id}' from LLM to Python",
                    description=(
                        f"Node '{node.node_id}' exhibits rule-based/high-determinism behavior "
                        f"(~{c_tok:.0f} completion tokens). Compiling to deterministic code eliminates 100% LLM cost."
                    ),
                    target_nodes=[node.node_id],
                    estimated_latency_reduction_pct=90.0,
                    estimated_token_reduction_pct=100.0,
                    estimated_cost_reduction_pct=100.0,
                    estimated_savings_usd_per_1k_runs=round(base_1k, 6),
                    confidence=0.80,
                    risk_level="medium",
                    requires_shadow_validation=True,
                    codemod_specs=[{"type": "compile_deterministic", "node_id": node.node_id, "source_file": node.source_file}],
                    evidence={"subtype": "deterministic_compile", "mean_completion_tokens": c_tok},
                )
            )
        elif is_passthrough:
            already_targeted.add(node.node_id)
            candidates.append(
                OptimizationCandidate(
                    candidate_id=f"topo_prune_{node.node_id}",
                    dimension="topology",
                    title=f"Prune pass-through LLM wrapper '{node.node_id}'",
                    description="Trivial formatter/passthrough LLM call can be folded into upstream schema serialization.",
                    target_nodes=[node.node_id],
                    estimated_latency_reduction_pct=85.0,
                    estimated_token_reduction_pct=100.0,
                    estimated_cost_reduction_pct=100.0,
                    estimated_savings_usd_per_1k_runs=round(base_1k, 6),
                    confidence=0.76,
                    risk_level="medium",
                    requires_shadow_validation=True,
                    codemod_specs=[{"type": "prune_passthrough", "node_id": node.node_id, "source_file": node.source_file}],
                    evidence={"subtype": "prune_passthrough"},
                )
            )

    # 2. DP Adjacent-Chain Consolidation (guardrails: pure_computation, not is_validation_gate, <=65% context window)
    # Find linear segments where each edge has outdegree==1 -> indegree==1
    visited_chain: set[str] = set()
    for node in graph.nodes:
        nid = node.node_id
        if nid in visited_chain or nid in already_targeted:
            continue
        if len(in_edges[nid]) == 1 and len(out_edges[in_edges[nid][0]]) == 1:
            # Wait for chain head
            prev = in_edges[nid][0]
            if not nmap[prev].is_validation_gate and prev not in already_targeted:
                continue

        chain: List[str] = [nid]
        cur = nid
        while len(out_edges[cur]) == 1:
            nxt = out_edges[cur][0]
            if nxt in chain or len(in_edges[nxt]) != 1:
                break
            chain.append(nxt)
            cur = nxt

        if len(chain) < 2:
            continue
        for c_id in chain:
            visited_chain.add(c_id)

        # Partition chain cleanly into eligible contiguous runs excluding validation gates / impure nodes / rule targets
        eligible_runs: List[List[str]] = []
        buf: List[str] = []
        for aid in chain:
            ag = nmap[aid]
            if ag.is_validation_gate or resolve_node_purity_status(ag) != "verified_pure" or len(ag.tools) > 0 or aid in already_targeted or ag.kind == "deterministic":
                if len(buf) >= 2:
                    eligible_runs.append(buf)
                buf = []
            else:
                buf.append(aid)
        if len(buf) >= 2:
            eligible_runs.append(buf)

        # DP segmentation over each eligible run respecting 65% context budget and balanced token mass
        for run in eligible_runs:
            first_model = nmap[run[0]].model.model_id or "openai/gpt-oss-120b"
            spec = MODEL_PRICING_CATALOG.get(first_model)
            ctx_budget = int((spec.context_window if spec else 65536) * max_context_fraction)

            # DP over segmentations [0..n]: merge slices [i..j] (size 2..3) saving shared prompt overhead
            n = len(run)
            node_toks = [_node_tokens(nmap[a], stats) for a in run]
            best_score = [0.0] * (n + 1)
            choice_prev = [i for i in range(n + 1)]

            for j in range(1, n + 1):
                # Option: keep node j-1 unmerged
                best_score[j] = best_score[j - 1]
                choice_prev[j] = j - 1
                for i in range(max(0, j - 3), j - 1):
                    seg_len = j - i
                    seg_prompt = sum(node_toks[k][0] for k in range(i, j))
                    seg_comp = sum(node_toks[k][1] for k in range(i, j))
                    if seg_prompt + seg_comp > ctx_budget:
                        continue
                    # Merging k agents saves inter-agent handoff repetition (~35% of downstream prompt tokens)
                    saved_prompt = sum(node_toks[k][0] * 0.35 for k in range(i + 1, j))
                    score = best_score[i] + saved_prompt + 25.0 * (seg_len - 1)
                    if score > best_score[j]:
                        best_score[j] = score
                        choice_prev[j] = i

            idx = n
            while idx > 0:
                prev_i = choice_prev[idx]
                if idx - prev_i >= 2:
                    grp = run[prev_i:idx]
                    grp_p = sum(_node_tokens(nmap[a], stats)[0] for a in grp)
                    grp_c = sum(_node_tokens(nmap[a], stats)[1] for a in grp)
                    saved_p = int(sum(_node_tokens(nmap[a], stats)[0] * 0.35 for a in grp[1:]))
                    indiv_1k = sum(
                        estimate_cost_usd(nmap[a].model.model_id or first_model, int(_node_tokens(nmap[a], stats)[0]), int(_node_tokens(nmap[a], stats)[1])) * 1000.0
                        for a in grp
                    )
                    base_1k = indiv_1k
                    opt_1k = estimate_cost_usd(first_model, int(max(1.0, grp_p - saved_p)), int(grp_c)) * 1000.0
                    sav_1k = round(max(0.0, base_1k - opt_1k), 6)
                    if indiv_1k > 0 and opt_1k >= indiv_1k * 0.98:
                        idx = prev_i
                        continue
                    candidates.append(
                        OptimizationCandidate(
                            candidate_id=f"topo_consolidate_{'_'.join(grp)}",
                            dimension="topology",
                            title=f"Consolidate sequential chain {grp} into single typed call",
                            description=(
                                f"DP chain merger verified {grp} are non-validator pure steps fitting well under "
                                f"{int(max_context_fraction * 100)}% context window, eliminating {len(grp) - 1} round-trip handoff(s)."
                            ),
                            target_nodes=grp,
                            estimated_latency_reduction_pct=round(min(50.0, 22.0 * (len(grp) - 1)), 2),
                            estimated_token_reduction_pct=round((saved_p / max(1.0, grp_p + grp_c)) * 100.0, 2),
                            estimated_cost_reduction_pct=round(((base_1k - opt_1k) / base_1k) * 100.0, 2) if base_1k > 0 else 0.0,
                            estimated_savings_usd_per_1k_runs=sav_1k,
                            confidence=0.78,
                            risk_level="medium",
                            requires_shadow_validation=True,
                            codemod_specs=[{"type": "consolidate_nodes", "nodes": grp}],
                            evidence={
                                "subtype": "dp_chain_consolidation",
                                "tokens_saved_per_run": saved_p,
                                "context_budget": ctx_budget,
                            },
                        )
                    )
                idx = prev_i

    candidates.extend(analyze_agent_prune(graph, stats, traces, exclude_nodes=already_targeted))
    return candidates
