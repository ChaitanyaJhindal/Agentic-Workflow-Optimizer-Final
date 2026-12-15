"""
Engine 7 Layer A Deterministic Lenses (Part 2):
  - Lens 3: Vertical Multi-Turn Decay, Structural Noise, Dead Compactor & Cross-Turn Leakage
  - Lens 4: Cyclic Retry Blast-Radius, Idempotent Repeats & Blind Validator Audit
  - Lens 5: Branch-Conditioned Context Entropy (Kitchen-Sink Scoping)
  - Lens 6: AST Guard & Imperative Prompt Rule Pair Extraction
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np

from awo.indexing.context_index import msg_content_text, segment_span_into_buckets
from awo.ir.context_models import (
    BranchEntropyFinding,
    CodeGuardRecord,
    PromptRuleRecord,
    RetryBlastFinding,
    TurnDecayFinding,
)
from awo.ir.models import ExecutionTrace, SpanRecord, WorkflowGraph, WorkflowStats
from awo.optimizers.context_lenses_a import _extract_identifiers, _find_cycles_in_edges, evaluate_cache_vs_prune
from awo.optimizers.context_window import compute_optimal_history_window
from awo.optimizers.prompt_opt import count_tokens

_ENTITY_RE = re.compile(r"\b(?:[A-Z]{2,}-\d+|\d{4}-\d{2}-\d{2}|[a-z]+_[0-9a-zA-Z]{3,}|\d{4,})\b")


def turn_decay_audit(
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
    pinned_ids: Optional[Set[str]] = None,
) -> List[TurnDecayFinding]:
    """Lens 3: Multi-turn token growth slope, structural noise, dead compactor & cross-turn contamination."""
    pinned = pinned_ids or set()
    nmap = graph.node_map()
    by_node_sess: Dict[str, Dict[str, List[Tuple[int, SpanRecord, int, float]]]] = defaultdict(lambda: defaultdict(list))

    for tr in traces:
        for idx, sp in enumerate(tr.spans):
            sess = sp.session_id or tr.session_id
            turn = sp.turn_index if sp.turn_index is not None else tr.turn_index
            if not sess and sp.messages:
                # Infer synthetic turn count from multi-turn message list in a single trace
                u_count = sum(1 for m in sp.messages if str(m.get("role") or "").lower() == "user")
                if u_count >= 2:
                    sess = tr.trace_id
                    turn = u_count
            if not sess:
                continue
            bk, _, noise = segment_span_into_buckets(sp, nmap.get(sp.node_id))
            hist_tok = bk.conversation_history + bk.runtime_data_or_tool_outputs
            by_node_sess[sp.node_id][sess].append((turn if turn is not None else idx, sp, hist_tok, noise))

    findings: List[TurnDecayFinding] = []
    for nid, sess_map in sorted(by_node_sess.items()):
        if f"turn:{nid}" in pinned:
            continue
        node = nmap.get(nid)
        ast_fx = (node.metadata.get("context_forensics") or {}) if node else {}
        comp_consts = ast_fx.get("compactor_constants") or {}

        slopes: List[float] = []
        noises: List[float] = []
        hist_at_max_turn: List[int] = []
        max_turn_obs = 0
        leaks: List[Dict[str, Any]] = []

        max_turns_cfg = comp_consts.get("max_turns") or comp_consts.get("window_size") or comp_consts.get("max_history")
        trigger_cfg = comp_consts.get("trigger_tokens") or comp_consts.get("compaction_tokens") or comp_consts.get("budget_tokens")

        for sess_id, items in sess_map.items():
            items.sort(key=lambda x: x[0])
            xs = [float(x[0]) for x in items]
            ys = [float(x[1].prompt_tokens or x[2]) for x in items]
            noises.extend(x[3] for x in items)
            if items:
                max_turn_obs = max(max_turn_obs, int(items[-1][0]))
            if len(xs) >= 2 and len(set(xs)) >= 2:
                slope = float(np.polyfit(xs, ys, 1)[0])
                slopes.append(slope)
            for t_i, sp_i, h_tok, _ in items:
                if max_turns_cfg and t_i >= int(max_turns_cfg) - 1:
                    hist_at_max_turn.append(h_tok)

            # Cross-turn contamination: concrete entities in tool_calls(t) from raw output(t-1) absent in user(t)
            for pos in range(1, len(items)):
                prev_sp = items[pos - 1][1]
                cur_sp = items[pos][1]
                if not cur_sp.tool_calls:
                    continue
                prev_raw = json.dumps(prev_sp.output_payload, default=str) + " " + " ".join(
                    msg_content_text(m.get("content")) for m in prev_sp.messages if str(m.get("role") or "").lower() in ("assistant", "tool")
                )
                prev_ents = set(_ENTITY_RE.findall(prev_raw))
                cur_user = " ".join(msg_content_text(m.get("content")) for m in cur_sp.messages if str(m.get("role") or "").lower() == "user") or str(cur_sp.input_payload or "")
                user_ents = set(_ENTITY_RE.findall(cur_user))
                arg_ents = set(_ENTITY_RE.findall(json.dumps(cur_sp.tool_calls, default=str)))
                leaked = sorted((arg_ents & prev_ents) - user_ents)
                if leaked:
                    leaks.append({"session_id": sess_id, "turn": items[pos][0], "leaked_tokens": leaked[:6]})

        mean_slope = round(sum(slopes) / len(slopes), 2) if slopes else 0.0
        mean_noise = round(sum(noises) / len(noises), 4) if noises else 0.0
        dead_comp = False
        comp_details: Dict[str, Any] = dict(comp_consts)
        if max_turns_cfg and trigger_cfg:
            if hist_at_max_turn:
                p95_h = float(np.percentile(hist_at_max_turn, 95))
            else:
                last_h = max((x[2] for items in sess_map.values() for x in items), default=0)
                p95_h = float(last_h + max(0.0, mean_slope) * max(0, int(max_turns_cfg) - max_turn_obs))
            comp_details["observed_p95_history_tokens_at_boundary"] = round(p95_h, 1)
            if p95_h > 0 and p95_h < float(trigger_cfg):
                dead_comp = True

        if mean_slope >= 350 or mean_noise >= 0.30 or dead_comp or leaks:
            w_meta = compute_optimal_history_window(sess_map)
            w_star = int(w_meta["optimal_window_w"])
            w_rec = float(w_meta["window_recall_at_w"])
            saved = int(max(300.0, float(w_meta["estimated_tokens_saved_per_session"] or 0), mean_slope * max(1, max_turn_obs) * 0.45 + (400 if dead_comp else 0)))
            action = (
                f"Apply deterministic observation masking on raw tool/assistant outputs older than W={w_star} turn(s) "
                f"({w_rec*100:.0f}% lookback recall) while retaining error traces intact; lower compactor trigger below P95 turn window."
            )
            findings.append(
                TurnDecayFinding(
                    finding_id=f"turn_{nid}", node_id=nid, session_count=len(sess_map), max_turns_observed=max_turn_obs,
                    tokens_per_turn_slope=mean_slope, structural_noise_ratio=mean_noise, dead_compactor_detected=dead_comp,
                    compactor_details=comp_details, cross_turn_leaks=leaks[:6], preserves_error_signals=True,
                    optimal_window_w=w_star, window_recall_at_w=w_rec, window_curve=w_meta["window_curve"],
                    recommended_action=action, estimated_tokens_saved_per_session=saved,
                )
            )
    return findings


def retry_blast_radius(
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
    stats: WorkflowStats,
    pinned_ids: Optional[Set[str]] = None,
) -> List[RetryBlastFinding]:
    """Lens 4: Cyclic replay token multiplier, idempotent retries, blind validators & brittle fallbacks."""
    pinned = pinned_ids or set()
    nmap = graph.node_map()
    cycles = _find_cycles_in_edges(graph)

    # Also detect runtime sequence cycles
    for tr in traces:
        seq = [sp.node_id for sp in tr.spans]
        for i in range(len(seq)):
            for j in range(i + 1, len(seq)):
                if seq[j] == seq[i] and j - i >= 2:
                    sub = seq[i:j]
                    if sub not in cycles:
                        cycles.append(sub)

    def _node_pt(nid: str) -> int:
        ns = stats.node_stats.get(nid)
        if ns and ns.mean_prompt_tokens > 0:
            return int(ns.mean_prompt_tokens)
        n = nmap.get(nid)
        return max(150, n.prompt.estimated_prompt_tokens if n else 200)

    # Detect idempotent identical-input retries
    idempotent_counts: Dict[str, int] = defaultdict(int)
    for tr in traces:
        by_node: Dict[str, List[SpanRecord]] = defaultdict(list)
        for sp in tr.spans:
            by_node[sp.node_id].append(sp)
        for nid, sps in by_node.items():
            sps.sort(key=lambda s: s.attempt_index)
            for k in range(1, len(sps)):
                in_a = hashlib.sha1(json.dumps({"p": sps[k - 1].prompt_text, "i": sps[k - 1].input_payload, "m": sps[k - 1].messages}, sort_keys=True, default=str).encode()).hexdigest()
                in_b = hashlib.sha1(json.dumps({"p": sps[k].prompt_text, "i": sps[k].input_payload, "m": sps[k].messages}, sort_keys=True, default=str).encode()).hexdigest()
                out_a = hashlib.sha1(json.dumps({"o": sps[k - 1].output_payload, "e": sps[k - 1].error}, sort_keys=True, default=str).encode()).hexdigest()
                out_b = hashlib.sha1(json.dumps({"o": sps[k].output_payload, "e": sps[k].error}, sort_keys=True, default=str).encode()).hexdigest()
                if in_a == in_b and out_a == out_b and (sps[k].status != "ok" or sps[k].attempt_index > 0):
                    idempotent_counts[nid] += 1

    findings: List[RetryBlastFinding] = []
    seen_targets: Set[str] = set()
    for cyc in cycles:
        if len(cyc) < 1:
            continue
        back_tgt, failing = cyc[0], cyc[-1]
        key = f"retry:{failing}->{back_tgt}"
        if key in pinned or key in seen_targets:
            continue
        seen_targets.add(key)

        sum_pt = sum(_node_pt(n) for n in cyc)
        fail_pt = max(1, _node_pt(failing))
        mult = round(sum_pt / fail_pt, 2)
        idem = idempotent_counts.get(failing, 0) + sum(idempotent_counts.get(n, 0) for n in cyc)

        blind_val: Optional[str] = None
        brittle_fn: Optional[str] = None
        for n in cyc:
            fx = (nmap[n].metadata.get("context_forensics") or {}) if n in nmap else {}
            if not fx.get("reads_root_input", True) and (nmap[n].is_validation_gate or nmap[n].kind == "router"):
                blind_val = n
            if fx.get("brittle_fallbacks"):
                brittle_fn = str(fx["brittle_fallbacks"][0].get("location") or n)

        if mult > 1.5 or idem > 0 or blind_val or brittle_fn:
            saved = max(0, sum_pt - fail_pt) + idem * fail_pt
            findings.append(
                RetryBlastFinding(
                    finding_id=f"retry_{hashlib.sha1(key.encode()).hexdigest()[:8]}",
                    cycle_nodes=cyc,
                    failing_node_id=failing,
                    back_edge_target=back_tgt,
                    replay_token_multiplier=mult,
                    cumulative_replay_tokens=sum_pt,
                    idempotent_repeat_count=idem,
                    blind_validator_node=blind_val,
                    brittle_exhaustion_handler=brittle_fn,
                    recommended_back_edge_target=failing if mult > 1.5 else back_tgt,
                    estimated_tokens_saved=max(100, saved),
                )
            )

    for nid, idem in idempotent_counts.items():
        if idem > 0 and not any(f.failing_node_id == nid for f in findings) and f"retry:{nid}" not in pinned:
            f_pt = _node_pt(nid)
            findings.append(
                RetryBlastFinding(
                    finding_id=f"retry_idem_{nid}",
                    cycle_nodes=[nid],
                    failing_node_id=nid,
                    back_edge_target=nid,
                    replay_token_multiplier=round(1.0 + idem, 2),
                    cumulative_replay_tokens=f_pt * (1 + idem),
                    idempotent_repeat_count=idem,
                    recommended_back_edge_target=f"{nid}_with_error_feedback",
                    estimated_tokens_saved=f_pt * idem,
                )
            )
    return findings


def branch_variance_audit(
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
    pinned_ids: Optional[Set[str]] = None,
) -> List[BranchEntropyFinding]:
    """Lens 5: Branch x Context-Section Utilization Matrix catching Kitchen-Sink Scoping."""
    pinned = pinned_ids or set()
    nmap = graph.node_map()
    by_node_branch: Dict[str, Dict[str, List[Tuple[List[Dict[str, Any]], Set[str]]]]] = defaultdict(lambda: defaultdict(list))

    for tr in traces:
        for sp in tr.spans:
            bl = sp.branch_label or tr.branch_label
            if not bl:
                continue
            _, blks, _ = segment_span_into_buckets(sp, nmap.get(sp.node_id))
            consumed = _extract_identifiers(sp.output_payload) | _extract_identifiers(sp.tool_calls)
            by_node_branch[sp.node_id][bl].append((blks, consumed))

    findings: List[BranchEntropyFinding] = []
    for nid, bmap in sorted(by_node_branch.items()):
        if len(bmap) < 2:
            continue
        sec_stats: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
        sec_tokens: Dict[str, int] = {}
        for bl, items in bmap.items():
            for blks, consumed in items:
                for blk in blks:
                    if blk["tokens"] < 150:
                        continue
                    sec_lbl = str(blk["label"])
                    sec_tokens[sec_lbl] = max(sec_tokens.get(sec_lbl, 0), int(blk["tokens"]))
                    b_ids = _extract_identifiers(blk["text"])
                    sec_stats[sec_lbl][bl].append(len(b_ids & consumed) / max(1, len(b_ids)))

        node = nmap.get(nid)
        model_id = node.model.model_id if node else "openai/gpt-oss-120b"
        for sec_lbl, util_by_b in sorted(sec_stats.items()):
            bid = f"{nid}:branch:{sec_lbl}"
            if bid in pinned:
                continue
            avg_u = {bl: round(sum(vals) / len(vals), 4) for bl, vals in util_by_b.items()}
            zero_bs = sorted(bl for bl, u in avg_u.items() if u == 0.0)
            active_bs = sorted(bl for bl, u in avg_u.items() if u > 0.0)
            toks = sec_tokens.get(sec_lbl, 0)
            if toks >= 150 and zero_bs and active_bs:
                guard = evaluate_cache_vs_prune(toks, 512, model_id)
                findings.append(BranchEntropyFinding(
                    finding_id=f"branch_{hashlib.sha1(bid.encode()).hexdigest()[:8]}",
                    node_id=nid, section_id=sec_lbl, section_tokens=toks, branch_utilization=avg_u,
                    zero_util_branches=zero_bs, active_branches=active_bs, cache_break_even_passed=guard["cache_break_even_passed"],
                    recommended_strategy="branch_context_allowlist" if guard["cache_break_even_passed"] else "cache_safe_branch_suffix",
                    estimated_tokens_saved=toks,
                ))
    return findings


def extract_guard_and_rule_pairs(graph: WorkflowGraph) -> Tuple[List[CodeGuardRecord], List[PromptRuleRecord]]:
    """Lens 6: Pair AST code invariants with imperative static prompt constraints."""
    guards: List[CodeGuardRecord] = []
    rules: List[PromptRuleRecord] = []
    seen_guards: Set[str] = set()

    for node in graph.nodes:
        fx = node.metadata.get("context_forensics") or {}
        for g in fx.get("guards") or []:
            gid = f"{node.node_id}:{g.get('guard_kind')}:{g.get('name')}:{g.get('line_number')}"
            if gid not in seen_guards:
                seen_guards.add(gid)
                guards.append(CodeGuardRecord(
                    guard_id=gid, node_id=node.node_id, guard_kind=g.get("guard_kind", "pydantic_model"),
                    source_file=str(g.get("source_file") or node.source_file), line_number=int(g.get("line_number") or 0),
                    enforced_fields=list(g.get("enforced_fields") or []), enforced_literals=list(g.get("enforced_literals") or []),
                    summary=str(g.get("summary") or ""),
                ))
        for r_idx, r in enumerate(fx.get("imperative_rules") or []):
            sent = str(r.get("sentence") or "").strip()
            if not sent:
                continue
            rules.append(PromptRuleRecord(
                rule_id=f"rule_{node.node_id}_{r_idx}", node_id=node.node_id, source_file=node.source_file,
                sentence=sent, tokens=count_tokens(sent), imperative_markers=list(r.get("markers") or []),
                referenced_terms=list(r.get("terms") or []),
            ))
    return guards, rules
