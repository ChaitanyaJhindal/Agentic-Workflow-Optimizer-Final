"""
Engine 7 Virtual State Projection, Candidate/Roadmap Builders & Counterfactual Verification Gate.
Split cleanly from `context_bloat.py` to keep every AWO module <= 350 lines.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

from awo.evaluation.gate import GateThresholds, VerificationGate
from awo.indexing.context_index import msg_content_text
from awo.ir.context_models import (
    CausalPinEntry,
    DeadContextFinding,
    DeepContextAuditReport,
    PrefixCacheFinding,
    RemediationPrescription,
)
from awo.ir.models import ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.providers.base import estimate_cost_usd
from awo.sandbox.shadow_runner import ShadowSamplePair


def project_virtual_fixes(
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
    prefix_findings: List[PrefixCacheFinding],
    dead_blocks: List[DeadContextFinding],
    dead_block_verdicts: Dict[str, str],
    turn_nodes: Set[str],
    retry_edges: List[Tuple[str, str, str]],
    branch_sections: List[Tuple[str, str, List[str]]],
    redundant_rules: Dict[str, List[str]],
) -> None:
    """Apply accepted fixes to a virtual copy of `(graph, traces)` for fixed-point convergence."""
    nmap = graph.node_map()
    for pf in prefix_findings:
        n = nmap.get(pf.node_id)
        if n:
            fx = n.metadata.setdefault("context_forensics", {})
            fx["prefix_breakpoints"] = []
            fx["cache_control_wired"] = True
            n.prompt.static_prefix_chars = len(n.prompt.system_prompt)
        for tr in traces:
            for sp in tr.spans:
                if sp.node_id == pf.node_id:
                    sp.cache_control_wired = True
                    sp.cached_tokens = max(sp.cached_tokens, max(512, pf.static_mass_tokens))
                    if pf.non_deterministic_serialization and sp.tool_schemas:
                        sp.tool_schemas = sorted(sp.tool_schemas, key=lambda x: str((x.get("function") or {}).get("name") or x.get("name") or ""))
                    if sp.messages and sp.messages[0].get("role") == "system":
                        txt = msg_content_text(sp.messages[0].get("content"))
                        if "\n" in txt and pf.first_divergence_line == 1:
                            sp.messages[0]["content"] = txt.split("\n", 1)[1] if len(txt.splitlines()) > 1 else txt

    dead_labels_by_node: Dict[str, Set[str]] = {}
    for df in dead_blocks:
        if dead_block_verdicts.get(df.block_id) != "CAUSALLY_REQUIRED":
            dead_labels_by_node.setdefault(df.node_id, set()).add(df.block_label)

    for tr in traces:
        for sp in tr.spans:
            dlabels = dead_labels_by_node.get(sp.node_id)
            if dlabels:
                kept_tools = []
                for idx, ts in enumerate(sp.tool_schemas):
                    fn = (ts.get("function") if isinstance(ts.get("function"), dict) else ts) or {}
                    if f"tool:{fn.get('name') or f'tool_{idx}'}" not in dlabels:
                        kept_tools.append(ts)
                sp.tool_schemas = kept_tools
                for m in sp.messages:
                    if str(m.get("role") or "").lower() == "user":
                        c_txt = msg_content_text(m.get("content"))
                        for lbl in dlabels:
                            c_txt = c_txt.replace(lbl, "")
                        if any(f"{p}_{idx}" in dlabels for p in ("rag_block", "schema_block", "runtime_block") for idx in range(len(sp.messages))):
                            pass
                        m["content"] = c_txt
                sp.messages = [m for idx, m in enumerate(sp.messages) if not (
                    str(m.get("role") or "").lower() in ("user", "system", "tool") and (
                        any(f"{p}_{idx}" in dlabels for p in ("rag_block", "schema_block", "schema_msg", "runtime_block", "tool_output"))
                    )
                )]

            if sp.node_id in turn_nodes:
                sp.prompt_tokens = min(sp.prompt_tokens, 600)
                sp.tool_calls = []
                for m in sp.messages:
                    if str(m.get("role") or "").lower() in ("assistant", "tool"):
                        m["content"] = "[masked_turn_observation]"
                if sp.node_id in nmap:
                    nmap[sp.node_id].metadata.setdefault("context_forensics", {})["compactor_constants"] = {}

        dedup_spans = []
        seen_att: Set[Tuple[str, int]] = set()
        for sp in tr.spans:
            if sp.attempt_index > 0 and (sp.node_id, sp.attempt_index) not in seen_att:
                seen_att.add((sp.node_id, sp.attempt_index))
                continue
            dedup_spans.append(sp)
        tr.spans = dedup_spans

    for nid, sents in redundant_rules.items():
        n = nmap.get(nid)
        if n and n.prompt.system_prompt:
            sp_txt = n.prompt.system_prompt
            for s in sents:
                sp_txt = sp_txt.replace(s, "")
            n.prompt.system_prompt = sp_txt.strip()

    if retry_edges:
        bad = {(failing, back_tgt) for failing, back_tgt, _ in retry_edges}
        graph.edges = [e for e in graph.edges if (e.source_node, e.target_node) not in bad and (e.target_node, e.source_node) not in bad]

    # Remove dead split sub-sections cleanly (used by both Lens 2 sub-sections & Lens 5 branch scoping)
    strip_headers: Dict[str, Set[str]] = {nid: set(lbls) for nid, lbls in dead_labels_by_node.items()}
    for nid, sec_lbl, _ in branch_sections:
        strip_headers.setdefault(nid, set()).add(sec_lbl)
    for nid, hdrs in strip_headers.items():
        clean_hdrs = {h for h in hdrs if not h.startswith("tool:")}
        if not clean_hdrs:
            continue
        for tr in traces:
            for sp in tr.spans:
                if sp.node_id != nid:
                    continue
                for m in sp.messages:
                    txt = msg_content_text(m.get("content"))
                    for h in clean_hdrs:
                        if h in txt:
                            kept_parts = [p for p in txt.split("\n\n") if h not in p]
                            txt = "\n\n".join(kept_parts)
                    m["content"] = txt


def node_model_cost_1k(graph: WorkflowGraph, stats: WorkflowStats, nid: str, base_tok: int, saved_tok: int) -> Tuple[float, float, float]:
    n = graph.node_map().get(nid)
    m_id = (n.model.model_id if n else None) or "openai/gpt-oss-120b"
    ns = stats.node_stats.get(nid)
    pt = int(ns.mean_prompt_tokens) if ns and ns.mean_prompt_tokens > 0 else max(base_tok, saved_tok + 120)
    ct = int(ns.mean_completion_tokens) if ns and ns.mean_completion_tokens > 0 else 100
    b_1k = estimate_cost_usd(m_id, pt, ct) * 1000.0
    o_1k = estimate_cost_usd(m_id, max(10, pt - saved_tok), ct) * 1000.0
    sav_1k = round(max(0.0, b_1k - o_1k), 6)
    cost_pct = round(((b_1k - o_1k) / max(1e-9, b_1k)) * 100.0, 2) if b_1k > 0 else 0.0
    tok_pct = round(min(92.0, (saved_tok / max(1, pt + ct)) * 100.0), 2)
    return sav_1k, cost_pct, tok_pct


def build_candidates_and_roadmap(
    graph: WorkflowGraph, stats: WorkflowStats, prefixes: List[PrefixCacheFinding],
    dead_list: List[DeadContextFinding], dead_verdicts: Dict[str, Any], turn_list: List[Any],
    retry_list: List[Any], branch_list: List[Any], rule_verdicts: List[Any],
) -> Tuple[List[OptimizationCandidate], List[RemediationPrescription]]:
    cands: List[OptimizationCandidate] = []
    roadmap: List[RemediationPrescription] = []
    nmap = graph.node_map()

    for pf in prefixes:
        m_id = nmap[pf.node_id].model.model_id if pf.node_id in nmap else "openai/gpt-oss-120b"
        b_c = estimate_cost_usd(m_id, max(pf.static_mass_tokens, 1024), 100) * 1000.0
        o_c = estimate_cost_usd(m_id, max(pf.static_mass_tokens, 1024), 100, cached_tokens=pf.estimated_tokens_cacheable) * 1000.0
        sav_1k = round(max(0.0, b_c - o_c), 6)
        cost_pct = round(((b_c - o_c) / max(1e-9, b_c)) * 100.0, 2) if b_c > 0 else 25.0
        cid = f"ctx_prefix_sabotage_{pf.node_id}"
        cands.append(OptimizationCandidate(
            candidate_id=cid, dimension="context_bloat", title=f"Fix prefix cache break on '{pf.node_id}' (LCP {pf.lcp_tokens} vs {pf.static_mass_tokens} static)",
            description=f"Prefix diverges at byte {pf.first_divergence_byte} ({pf.ast_culprit_location}: {pf.ast_culprit_expr}). {pf.recommended_split}",
            target_nodes=[pf.node_id], estimated_latency_reduction_pct=round(min(30.0, (1.0 - pf.lcp_ratio) * 28.0), 2),
            estimated_cost_reduction_pct=cost_pct, estimated_savings_usd_per_1k_runs=sav_1k, confidence=0.92, risk_level="low",
            codemod_specs=[{"type": "stabilize_prompt_prefix_split", "node_id": pf.node_id, "source_file": nmap[pf.node_id].source_file if pf.node_id in nmap else "", "divergence_line": pf.first_divergence_line}],
            evidence={"subtype": "ctx_prefix_sabotage", "lcp_tokens": pf.lcp_tokens, "static_mass_tokens": pf.static_mass_tokens, "estimated_tokens_saved": pf.estimated_tokens_cacheable},
        ))
        roadmap.append(RemediationPrescription(prescription_id=cid, node_id=pf.node_id, category="prefix_cache", title=cands[-1].title, action=pf.recommended_split, expected_tokens_saved=pf.estimated_tokens_cacheable, latency_impact_pct=cands[-1].estimated_latency_reduction_pct, safety_confidence=0.92, cache_safe=True))

    dead_by_node: Dict[str, List[DeadContextFinding]] = {}
    for df in dead_list:
        v = dead_verdicts.get(df.block_id)
        if not (v and v.verdict == "CAUSALLY_REQUIRED"):
            dead_by_node.setdefault(df.node_id, []).append(df)
    for nid, items in dead_by_node.items():
        tot_tok = sum(i.tokens for i in items)
        sav_1k, c_pct, t_pct = node_model_cost_1k(graph, stats, nid, tot_tok + 200, tot_tok)
        cid = f"ctx_dead_context_{nid}"
        cands.append(OptimizationCandidate(
            candidate_id=cid, dimension="context_bloat", title=f"Strip/defer {len(items)} unused context block(s) on '{nid}' (-{tot_tok} tok)",
            description=f"Blocks ({', '.join(i.block_label for i in items[:4])}) have <2% utilization across outputs & downstream steps.",
            target_nodes=[nid], estimated_latency_reduction_pct=round(min(22.0, t_pct * 0.35), 2),
            estimated_token_reduction_pct=t_pct, estimated_cost_reduction_pct=c_pct, estimated_savings_usd_per_1k_runs=sav_1k,
            confidence=0.88, risk_level="low", requires_shadow_validation=True,
            codemod_specs=[{"type": "strip_dead_context_blocks", "node_id": nid, "block_ids": [i.block_id for i in items], "strategy": items[0].recommended_strategy}],
            evidence={"subtype": "ctx_dead_context", "block_ids": [i.block_id for i in items], "overlapping_fields": [f for i in items for f in i.overlapping_fields], "estimated_tokens_saved": tot_tok},
        ))
        roadmap.append(RemediationPrescription(prescription_id=cid, node_id=nid, category="dead_context", title=cands[-1].title, action=f"Apply {items[0].recommended_strategy} on {[i.block_label for i in items[:4]]}.", expected_tokens_saved=tot_tok, latency_impact_pct=cands[-1].estimated_latency_reduction_pct, safety_confidence=0.88, cache_safe=all(i.cache_break_even_passed for i in items)))

    for tf in turn_list:
        sav_tok = tf.estimated_tokens_saved_per_session
        sav_1k, c_pct, t_pct = node_model_cost_1k(graph, stats, tf.node_id, sav_tok + 300, sav_tok)
        sub = "ctx_dead_compactor" if tf.dead_compactor_detected else ("ctx_cross_turn_leak" if tf.cross_turn_leaks else "ctx_turn_masking")
        cid = f"{sub}_{tf.node_id}"
        cands.append(OptimizationCandidate(
            candidate_id=cid, dimension="context_bloat", title=f"Bound multi-turn noise ({tf.structural_noise_ratio*100:.0f}% noise) on '{tf.node_id}'",
            description=tf.recommended_action, target_nodes=[tf.node_id], estimated_latency_reduction_pct=15.0,
            estimated_token_reduction_pct=t_pct, estimated_cost_reduction_pct=c_pct, estimated_savings_usd_per_1k_runs=sav_1k,
            confidence=0.86, risk_level="low", requires_shadow_validation=True,
            codemod_specs=[{"type": "apply_context_window_compaction", "node_id": tf.node_id, "preserve_errors": True}],
            evidence={"subtype": sub, "dead_compactor": tf.dead_compactor_detected, "leaks": len(tf.cross_turn_leaks), "estimated_tokens_saved": sav_tok},
        ))
        roadmap.append(RemediationPrescription(prescription_id=cid, node_id=tf.node_id, category="turn_decay", title=cands[-1].title, action=tf.recommended_action, expected_tokens_saved=sav_tok, latency_impact_pct=15.0, safety_confidence=0.86, cache_safe=True))

    for rf in retry_list:
        sub = "ctx_idempotent_retry" if rf.idempotent_repeat_count > 0 else ("ctx_blind_validator" if rf.blind_validator_node else "ctx_retry_blast")
        cid = f"{sub}_{rf.failing_node_id}"
        sav_1k, c_pct, t_pct = node_model_cost_1k(graph, stats, rf.failing_node_id, rf.cumulative_replay_tokens, rf.estimated_tokens_saved)
        act = f"Narrow back-edge target to '{rf.recommended_back_edge_target}'" + (f"; pass root input to '{rf.blind_validator_node}'" if rf.blind_validator_node else "")
        cands.append(OptimizationCandidate(
            candidate_id=cid, dimension="context_bloat", title=f"Fix retry blast ({rf.replay_token_multiplier}x replay) at '{rf.failing_node_id}'",
            description=act, target_nodes=list(dict.fromkeys([rf.failing_node_id, *rf.cycle_nodes])),
            estimated_latency_reduction_pct=round(min(40.0, rf.replay_token_multiplier * 12.0), 2),
            estimated_token_reduction_pct=t_pct, estimated_cost_reduction_pct=c_pct, estimated_savings_usd_per_1k_runs=sav_1k,
            confidence=0.87, risk_level="medium", requires_shadow_validation=True,
            codemod_specs=[{"type": "narrow_retry_target", "failing_node": rf.failing_node_id, "recommended_target": rf.recommended_back_edge_target, "blind_validator": rf.blind_validator_node}],
            evidence={"subtype": sub, "multiplier": rf.replay_token_multiplier, "idempotent_repeats": rf.idempotent_repeat_count, "estimated_tokens_saved": rf.estimated_tokens_saved},
        ))
        roadmap.append(RemediationPrescription(prescription_id=cid, node_id=rf.failing_node_id, category="retry_control_flow", title=cands[-1].title, action=act, expected_tokens_saved=rf.estimated_tokens_saved, latency_impact_pct=cands[-1].estimated_latency_reduction_pct, safety_confidence=0.87, cache_safe=True))

    for bf in branch_list:
        sav_1k, c_pct, t_pct = node_model_cost_1k(graph, stats, bf.node_id, bf.section_tokens + 200, bf.estimated_tokens_saved)
        cid = f"ctx_branch_scope_{bf.node_id}_{bf.finding_id[-4:]}"
        cands.append(OptimizationCandidate(
            candidate_id=cid, dimension="context_bloat", title=f"Scope section '{bf.section_id}' out of {bf.zero_util_branches} branch(es) on '{bf.node_id}'",
            description=f"Zero utilization on branches {bf.zero_util_branches} vs active on {bf.active_branches}; apply {bf.recommended_strategy}.",
            target_nodes=[bf.node_id], estimated_latency_reduction_pct=8.0, estimated_token_reduction_pct=t_pct,
            estimated_cost_reduction_pct=c_pct, estimated_savings_usd_per_1k_runs=sav_1k, confidence=0.86, risk_level="low", requires_shadow_validation=True,
            codemod_specs=[{"type": "scope_branch_context", "node_id": bf.node_id, "section_id": bf.section_id, "zero_branches": bf.zero_util_branches}],
            evidence={"subtype": "ctx_branch_scope", "block_ids": [f"{bf.node_id}:branch:{bf.section_id}"], "estimated_tokens_saved": bf.estimated_tokens_saved},
        ))
        roadmap.append(RemediationPrescription(prescription_id=cid, node_id=bf.node_id, category="branch_entropy", title=cands[-1].title, action=f"Apply {bf.recommended_strategy} for branches {bf.zero_util_branches}.", expected_tokens_saved=bf.estimated_tokens_saved, latency_impact_pct=8.0, safety_confidence=0.86, cache_safe=bf.cache_break_even_passed))

    rules_by_node: Dict[str, List[Any]] = {}
    for rv in rule_verdicts:
        if rv.verdict in ("REDUNDANT_WITH_CODE", "PARTIALLY_COVERED") and rv.estimated_tokens_saved > 0:
            rules_by_node.setdefault(rv.node_id, []).append(rv)
    for nid, rvs in rules_by_node.items():
        sav_tok = sum(r.estimated_tokens_saved for r in rvs)
        sav_1k, c_pct, t_pct = node_model_cost_1k(graph, stats, nid, sav_tok + 120, sav_tok)
        cid = f"ctx_rule_dedup_{nid}"
        cands.append(OptimizationCandidate(
            candidate_id=cid, dimension="context_bloat", title=f"Remove {len(rvs)} code-guarded rule(s) from '{nid}' prompt (-{sav_tok} tok)",
            description=f"Rules already enforced in runtime schemas/validators ({rvs[0].matched_guard[:80]}).",
            target_nodes=[nid], estimated_latency_reduction_pct=5.0, estimated_token_reduction_pct=t_pct,
            estimated_cost_reduction_pct=c_pct, estimated_savings_usd_per_1k_runs=sav_1k, confidence=0.89, risk_level="low", requires_shadow_validation=True,
            codemod_specs=[{"type": "deduplicate_guarded_prompt_rules", "node_id": nid, "rule_ids": [r.rule_id for r in rvs]}],
            evidence={"subtype": "ctx_rule_dedup", "estimated_tokens_saved": sav_tok},
        ))
        roadmap.append(RemediationPrescription(prescription_id=cid, node_id=nid, category="code_vs_prompt", title=cands[-1].title, action=f"Delete/compress {len(rvs)} rules already enforced by AST guards.", expected_tokens_saved=sav_tok, latency_impact_pct=5.0, safety_confidence=0.89, cache_safe=True))

    return cands, roadmap


def verify_context_candidates_counterfactually(
    workflow_id: str,
    candidates: List[OptimizationCandidate],
    shadow_pairs_by_cid: Dict[str, List[ShadowSamplePair]],
    report: DeepContextAuditReport,
    *,
    explicit_decision_fields: Optional[Iterable[str]] = None,
    judge_callable: Optional[Callable[[Any, Any], Dict[str, Any]]] = None,
) -> Tuple[List[OptimizationCandidate], List[CausalPinEntry]]:
    """Layer C Counterfactual 4-Tier Gate: auto-revert & pin any stripped block causing regression."""
    gate = VerificationGate()
    accepted: List[OptimizationCandidate] = []
    new_pins: List[CausalPinEntry] = []
    for c in candidates:
        pairs = shadow_pairs_by_cid.get(c.candidate_id)
        if not pairs:
            accepted.append(c)
            continue
        rep = gate.evaluate(
            workflow_id, [c.candidate_id], pairs,
            thresholds=GateThresholds(min_tier0_pass_rate=1.0, max_decision_flips=0),
            explicit_decision_fields=explicit_decision_fields, judge_callable=judge_callable, grey_zone_only=True,
        )
        p_entry = next((p for p in report.remediation_roadmap if p.prescription_id == c.candidate_id), None)
        if rep.passed:
            accepted.append(c)
            if p_entry:
                p_entry.gate_verified = True
        else:
            if p_entry:
                p_entry.gate_verified = False
            for bid in list((c.evidence or {}).get("block_ids") or [c.candidate_id]):
                pin = CausalPinEntry(
                    block_id=str(bid), node_id=c.target_nodes[0] if c.target_nodes else "workflow",
                    reason=f"CAUSALLY_REQUIRED: auto-reverted ({'; '.join(rep.failures[:2])})",
                    reverted_candidate_id=c.candidate_id, decision_flips=rep.tier1_decision_flips,
                )
                new_pins.append(pin)
                report.causal_pin_ledger.append(pin)
    return accepted, new_pins
