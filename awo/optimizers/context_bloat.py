"""
Engine 7 Coordinator: Universal Deep Context-Bloat & Control-Flow Forensics Optimizer.
Runs Layer A deterministic lenses + Layer B selective reasoning inside a bounded
fixed-point convergence loop with KV-Cache break-even guard, Causal Pin Ledger,
Layer C Counterfactual 4-Tier Verification, and mathematical idempotence check.
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.ir.context_models import (
    CausalPinEntry,
    ConvergencePassSummary,
    DeepContextAuditReport,
    DeadContextFinding,
    PrefixCacheFinding,
    PromptBucketBreakdown,
)
from awo.ir.models import ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.context_candidates import (
    build_candidates_and_roadmap,
    project_virtual_fixes,
    verify_context_candidates_counterfactually,
)
from awo.optimizers.context_lenses_a import dead_context_audit, infer_topology_fingerprint, lcp_prefix_audit
from awo.optimizers.context_lenses_b import (
    branch_variance_audit,
    extract_guard_and_rule_pairs,
    retry_blast_radius,
    turn_decay_audit,
)
from awo.optimizers.context_reasoner import (
    MAX_CARDS_PER_AUDIT,
    deduplicate_code_vs_prompt_rules,
    synthesize_architectural_remediations,
    verify_dead_context_blocks,
)
from awo.providers.base import BaseLLMProvider

__all__ = ["DeepContextBloatEngine", "analyze_context_bloat", "verify_context_candidates_counterfactually"]


class DeepContextBloatEngine:
    """Bounded Fixed-Point Engine 7 Orchestrator."""

    def analyze(
        self,
        graph: WorkflowGraph,
        stats: WorkflowStats,
        traces: List[ExecutionTrace],
        *,
        provider: str = "openrouter",
        llm_provider: Optional[BaseLLMProvider] = None,
        use_llm_reasoning: bool = True,
        max_passes: int = 3,
        pinned_entries: Optional[List[CausalPinEntry]] = None,
    ) -> Tuple[List[OptimizationCandidate], DeepContextAuditReport]:
        del provider
        work_graph = copy.deepcopy(graph)
        work_traces = copy.deepcopy(traces)
        causal_ledger: List[CausalPinEntry] = list(pinned_entries or [])
        pinned_ids: Set[str] = {p.block_id for p in causal_ledger}

        fp = infer_topology_fingerprint(work_graph, work_traces)
        all_prefix: List[PrefixCacheFinding] = []
        all_dead: List[DeadContextFinding] = []
        all_turn, all_retry, all_branch = [], [], []
        all_guards, all_rules, all_rule_verdicts = [], [], []
        all_dead_verdicts: Dict[str, Any] = {}
        passes: List[ConvergencePassSummary] = []

        base_buckets: List[PromptBucketBreakdown] = []
        base_elig, cards_sent = 100.0, 0
        seen_prefix: Set[str] = set()
        seen_dead: Set[str] = set()
        seen_turn: Set[str] = set()
        seen_retry: Set[str] = set()
        seen_branch: Set[str] = set()
        seen_rules: Set[str] = set()

        for p_idx in range(1, max(1, max_passes) + 1):
            p_finds, p_elig = lcp_prefix_audit(work_graph, work_traces, stats, pinned_ids=pinned_ids | seen_prefix)
            buckets, d_finds = dead_context_audit(work_graph, work_traces, pinned_ids=pinned_ids | seen_dead)
            if p_idx == 1:
                base_buckets, base_elig = buckets, p_elig

            cur_fp = infer_topology_fingerprint(work_graph, work_traces)
            t_finds = turn_decay_audit(work_graph, work_traces, pinned_ids=pinned_ids | seen_turn) if "turn_decay_audit" in cur_fp.active_lenses else []
            r_finds = retry_blast_radius(work_graph, work_traces, stats, pinned_ids=pinned_ids | seen_retry) if "retry_blast_radius" in cur_fp.active_lenses else []
            b_finds = branch_variance_audit(work_graph, work_traces, pinned_ids=pinned_ids | seen_branch) if "branch_variance_audit" in cur_fp.active_lenses else []
            g_recs, r_recs = extract_guard_and_rule_pairs(work_graph) if "code_vs_prompt_guard_audit" in cur_fp.active_lenses else ([], [])
            new_rules = [r for r in r_recs if r.rule_id not in seen_rules]

            new_cnt = len(p_finds) + len(d_finds) + len(t_finds) + len(r_finds) + len(b_finds) + (1 if new_rules and g_recs else 0)
            if new_cnt == 0:
                passes.append(ConvergencePassSummary(pass_index=p_idx, new_findings=0, incremental_tokens_saved=0, incremental_token_delta_pct=0.0, stopped_reason="fixed_point_zero_new_findings"))
                break

            rem_budget = max(0, MAX_CARDS_PER_AUDIT - cards_sent)
            rv_list, c1 = deduplicate_code_vs_prompt_rules(g_recs, new_rules, provider=llm_provider, use_llm_reasoning=use_llm_reasoning, card_budget=min(4, rem_budget))
            dv_list, c2 = verify_dead_context_blocks(d_finds, work_graph, provider=llm_provider, use_llm_reasoning=use_llm_reasoning, card_budget=min(5, max(0, rem_budget - c1)))
            cards_sent += c1 + c2

            dv_map = {v.block_id: v.verdict for v in dv_list}
            for dv in dv_list:
                all_dead_verdicts[dv.block_id] = dv
                if dv.verdict == "CAUSALLY_REQUIRED" and dv.block_id not in pinned_ids:
                    pinned_ids.add(dv.block_id)
                    causal_ledger.append(CausalPinEntry(block_id=dv.block_id, node_id=dv.node_id, reason=dv.rationale))

            inc_tok = (
                sum(x.estimated_tokens_cacheable // 2 for x in p_finds)
                + sum(v.estimated_tokens_saved for v in dv_list if v.verdict != "CAUSALLY_REQUIRED")
                + sum(x.estimated_tokens_saved_per_session for x in t_finds)
                + sum(x.estimated_tokens_saved for x in r_finds)
                + sum(x.estimated_tokens_saved for x in b_finds)
                + sum(v.estimated_tokens_saved for v in rv_list if v.verdict != "MUST_KEEP_IN_PROMPT")
            )
            delta_pct = round((inc_tok / max(1, sum(bk.total_tokens for bk in base_buckets))) * 100.0, 2)

            all_prefix.extend(p_finds)
            all_dead.extend(d_finds)
            all_turn.extend(t_finds)
            all_retry.extend(r_finds)
            all_branch.extend(b_finds)
            all_guards = g_recs or all_guards
            all_rules.extend(new_rules)
            all_rule_verdicts.extend(rv_list)

            seen_prefix.update(f"prefix:{x.node_id}" for x in p_finds)
            seen_dead.update(x.block_id for x in d_finds)
            seen_turn.update(f"turn:{x.node_id}" for x in t_finds)
            seen_retry.update(f"retry:{x.failing_node_id}->{x.back_edge_target}" for x in r_finds)
            seen_branch.update(f"{x.node_id}:branch:{x.section_id}" for x in b_finds)
            seen_rules.update(r.rule_id for r in new_rules)

            redundant_map: Dict[str, List[str]] = {}
            for rv in rv_list:
                if rv.verdict == "REDUNDANT_WITH_CODE":
                    src_r = next((r for r in new_rules if r.rule_id == rv.rule_id), None)
                    if src_r:
                        redundant_map.setdefault(rv.node_id, []).append(src_r.sentence)

            project_virtual_fixes(
                work_graph, work_traces, p_finds, d_finds, dv_map,
                {t.node_id for t in t_finds},
                [(r.failing_node_id, r.back_edge_target, r.recommended_back_edge_target) for r in r_finds],
                [(b.node_id, b.section_id, b.zero_util_branches) for b in b_finds],
                redundant_map,
            )

            stop_reason = "converged_below_1pct_delta" if delta_pct < 1.0 else ("max_passes_reached" if p_idx == max_passes else "")
            passes.append(ConvergencePassSummary(pass_index=p_idx, new_findings=new_cnt, incremental_tokens_saved=inc_tok, incremental_token_delta_pct=delta_pct, stopped_reason=stop_reason))
            if delta_pct < 1.0:
                break

        rem_p, _ = lcp_prefix_audit(work_graph, work_traces, stats, pinned_ids=pinned_ids)
        _, rem_d = dead_context_audit(work_graph, work_traces, pinned_ids=pinned_ids)
        rem_t = turn_decay_audit(work_graph, work_traces, pinned_ids=pinned_ids)
        rem_r = retry_blast_radius(work_graph, work_traces, stats, pinned_ids=pinned_ids)
        rem_b = branch_variance_audit(work_graph, work_traces, pinned_ids=pinned_ids)
        rem_total = len(rem_p) + len(rem_d) + len(rem_t) + len(rem_r) + len(rem_b)

        candidates, prescriptions = build_candidates_and_roadmap(
            graph, stats, all_prefix, all_dead, all_dead_verdicts, all_turn, all_retry, all_branch, all_rule_verdicts
        )
        prescriptions, c3 = synthesize_architectural_remediations(
            prescriptions, provider=llm_provider, use_llm_reasoning=use_llm_reasoning, remaining_card_budget=max(0, MAX_CARDS_PER_AUDIT - cards_sent),
        )
        cards_sent += c3

        tot_prompt = sum(b.total_tokens * max(1, b.call_count) for b in base_buckets) or sum(b.total_tokens for b in base_buckets)
        waste_by_node: Dict[str, int] = {}
        for c in candidates:
            sav_tok = int((c.evidence or {}).get("estimated_tokens_saved") or 0)
            for nid in c.target_nodes:
                waste_by_node[nid] = waste_by_node.get(nid, 0) + sav_tok
        for bk in base_buckets:
            bk.estimated_waste_tokens = waste_by_node.get(bk.node_id, 0)
            bk.waste_pct = round(min(95.0, (bk.estimated_waste_tokens / max(1, bk.total_tokens)) * 100.0), 1)
        tot_waste = sum(p.expected_tokens_saved for p in prescriptions)
        waste_pct = round(min(95.0, (tot_waste / max(1, tot_prompt)) * 100.0), 1) if tot_prompt > 0 else 0.0

        report = DeepContextAuditReport(
            workflow_id=graph.workflow_id, total_prompt_tokens_analyzed=tot_prompt, estimated_waste_tokens=tot_waste,
            waste_pct=waste_pct, prefix_cache_eligibility_score=base_elig, fingerprint=fp, bucket_table=base_buckets,
            prefix_findings=all_prefix, dead_context_findings=all_dead, turn_decay_findings=all_turn,
            retry_findings=all_retry, branch_findings=all_branch, code_guards=all_guards, prompt_rules=all_rules,
            rule_verdicts=all_rule_verdicts, dead_context_verdicts=list(all_dead_verdicts.values()),
            remediation_roadmap=prescriptions, causal_pin_ledger=causal_ledger, convergence_passes=passes,
            idempotent_remaining_findings=rem_total, llm_reasoning_used=bool(use_llm_reasoning and llm_provider is not None and cards_sent > 0), llm_cards_sent=cards_sent,
        )
        return candidates, report


def analyze_context_bloat(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: List[ExecutionTrace],
    *,
    provider: str = "openrouter",
    llm_provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
    max_passes: int = 3,
) -> Tuple[List[OptimizationCandidate], DeepContextAuditReport]:
    """Convenience entrypoint running Engine 7 bounded fixed-point audit."""
    return DeepContextBloatEngine().analyze(
        graph, stats, traces, provider=provider, llm_provider=llm_provider,
        use_llm_reasoning=use_llm_reasoning, max_passes=max_passes,
    )
