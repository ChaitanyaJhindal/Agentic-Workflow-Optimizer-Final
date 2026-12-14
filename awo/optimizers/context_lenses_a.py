"""
Engine 7 Layer A Deterministic Lenses (Part 1):
  - Dynamic TopologyFingerprint & KV-Cache Economics Break-Even Guard
  - Lens 1: Byte-Level Prefix-Cache Sabotage (`lcp_prefix_audit`)
  - Lens 2: Causal 6-Bucket Attribution & Dead-Context Audit (`dead_context_audit`)
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.indexing.context_index import render_span_wire_prompt, segment_span_into_buckets
from awo.ir.context_models import DeadContextFinding, PrefixCacheFinding, PromptBucketBreakdown, TopologyFingerprint
from awo.ir.models import ExecutionTrace, SpanRecord, WorkflowGraph, WorkflowStats
from awo.optimizers.prompt_opt import count_tokens
from awo.providers.base import estimate_cost_usd

_IDENT_RE = re.compile(r"[a-zA-Z_][a-zA-Z0-9_]{2,}")
_STOP_WORDS = frozenset({
    "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "have", "has", "not", "but",
    "you", "your", "can", "will", "should", "must", "never", "always", "only", "type", "string", "object",
    "properties", "required", "description", "true", "false", "null", "none", "json", "name", "function", "parameters",
})


def _extract_identifiers(obj_or_text: Any) -> Set[str]:
    raw = obj_or_text if isinstance(obj_or_text, str) else json.dumps(obj_or_text, ensure_ascii=False, default=str)
    return {m.lower() for m in _IDENT_RE.findall(raw)} - _STOP_WORDS


def _find_cycles_in_edges(graph: WorkflowGraph) -> List[List[str]]:
    adj: Dict[str, List[str]] = defaultdict(list)
    for e in graph.edges:
        if e.target_node not in adj[e.source_node]:
            adj[e.source_node].append(e.target_node)
    cycles: List[List[str]] = []
    seen_sigs: Set[Tuple[str, ...]] = set()

    def _dfs(start: str, cur: str, path: List[str], visited: Set[str]) -> None:
        for nxt in adj.get(cur, []):
            if nxt == start and len(path) >= 1:
                canon = tuple(sorted(path))
                if canon not in seen_sigs:
                    seen_sigs.add(canon)
                    cycles.append(list(path))
            elif nxt not in visited and len(path) < 8:
                visited.add(nxt)
                _dfs(start, nxt, path + [nxt], visited)
                visited.remove(nxt)

    for n in graph.nodes:
        _dfs(n.node_id, n.node_id, [n.node_id], {n.node_id})
    return cycles


def infer_topology_fingerprint(graph: WorkflowGraph, traces: List[ExecutionTrace]) -> TopologyFingerprint:
    """Dynamically infer agent topology & activate only applicable forensic lenses (zero hardcoding)."""
    sess_turns: Dict[str, Set[int]] = defaultdict(set)
    sess_counts: Dict[str, int] = defaultdict(int)
    multi_msg_turn, has_tool_loops, trace_revisits = False, False, False
    branches_by_node: Dict[str, Set[str]] = defaultdict(set)

    for tr in traces:
        seen_in_tr: Set[str] = set()
        tool_counts: Dict[str, int] = defaultdict(int)
        for sp in tr.spans:
            sid = sp.session_id or tr.session_id
            if sid:
                sess_counts[sid] += 1
                if sp.turn_index is not None:
                    sess_turns[sid].add(sp.turn_index)
            if sp.messages:
                roles = [str(m.get("role") or "").lower() for m in sp.messages]
                if roles.count("user") >= 2 and "assistant" in roles:
                    multi_msg_turn = True
                if "tool" in roles or sp.tool_calls or sp.tool_schemas:
                    tool_counts[sp.node_id] += 1
            elif sp.tool_calls or sp.tool_schemas:
                tool_counts[sp.node_id] += 1
            if sp.node_id in seen_in_tr or sp.attempt_index > 0:
                trace_revisits = True
            seen_in_tr.add(sp.node_id)
            if sp.branch_label or tr.branch_label:
                branches_by_node[sp.node_id].add(str(sp.branch_label or tr.branch_label))
        if any(c >= 2 for c in tool_counts.values()):
            has_tool_loops = True

    is_multi_turn = multi_msg_turn or any(len(ts) >= 2 for ts in sess_turns.values()) or any(c >= 2 for c in sess_counts.values())
    has_retry_loop_ast = any(bool((n.metadata.get("context_forensics") or {}).get("has_retry_loop")) for n in graph.nodes)
    if has_retry_loop_ast and any(len(n.tools) > 0 for n in graph.nodes):
        has_tool_loops = True
    graph_cycles = _find_cycles_in_edges(graph)
    has_retry_cycles = bool(graph_cycles) or trace_revisits or has_retry_loop_ast
    cond_out: Dict[str, int] = defaultdict(int)
    for e in graph.edges:
        if e.conditional:
            cond_out[e.source_node] += 1
    has_branching_router = any(len(bs) >= 2 for bs in branches_by_node.values()) or any(c >= 2 for c in cond_out.values())
    has_code_guards = any(bool((n.metadata.get("context_forensics") or {}).get("guards")) for n in graph.nodes)

    active, skipped = ["lcp_prefix_audit", "dead_context_audit"], []
    for flag, name in (
        (is_multi_turn or has_tool_loops, "turn_decay_audit"),
        (has_retry_cycles, "retry_blast_radius"),
        (has_branching_router, "branch_variance_audit"),
        (has_code_guards, "code_vs_prompt_guard_audit"),
    ):
        (active if flag else skipped).append(name)

    return TopologyFingerprint(
        is_multi_turn=is_multi_turn, has_tool_loops=has_tool_loops, has_retry_cycles=has_retry_cycles,
        has_branching_router=has_branching_router, has_code_guards=has_code_guards,
        active_lenses=active, skipped_lenses=skipped,
        signals={"sessions": len(sess_counts), "cycles": len(graph_cycles), "branch_nodes": [k for k, v in branches_by_node.items() if len(v) >= 2]},
    )


def evaluate_cache_vs_prune(
    tokens_stripped: int,
    invalidated_prefix_tokens: int,
    model_id: str,
    cached_discount: float = 0.75,
) -> Dict[str, Any]:
    """KV-cache economics break-even guard: never strip dynamically mid-prefix if cache invalidation costs more."""
    p_in = max(1e-9, estimate_cost_usd(model_id or "openai/gpt-oss-120b", 1000, 0) / 1000.0)
    gross_save = tokens_stripped * p_in
    cache_penalty = invalidated_prefix_tokens * (cached_discount * p_in)
    return {
        "cache_break_even_passed": bool(gross_save > cache_penalty or invalidated_prefix_tokens <= 0),
        "net_token_equiv": round(tokens_stripped - invalidated_prefix_tokens * cached_discount, 2),
    }


def _common_byte_prefix(strings: List[str]) -> int:
    if len(strings) < 2:
        return len(strings[0]) if strings else 0
    s0, limit = strings[0], min(len(s) for s in strings)
    for i in range(limit):
        if any(s[i] != s0[i] for s in strings[1:]):
            return i
    return limit


def lcp_prefix_audit(
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
    stats: WorkflowStats,
    pinned_ids: Optional[Set[str]] = None,
) -> Tuple[List[PrefixCacheFinding], float]:
    """Lens 1: Byte-0 LCP vs Static Mass & AST prefix sabotage forensics."""
    pinned = pinned_ids or set()
    nmap = graph.node_map()
    spans_by_node: Dict[str, List[SpanRecord]] = defaultdict(list)
    for tr in traces:
        for sp in tr.spans:
            spans_by_node[sp.node_id].append(sp)

    findings: List[PrefixCacheFinding] = []
    node_scores: List[float] = []

    for nid in sorted(set(nmap) | set(spans_by_node)):
        if f"prefix:{nid}" in pinned:
            continue
        node = nmap.get(nid)
        sps = spans_by_node.get(nid, [])
        ast_fx = (node.metadata.get("context_forensics") or {}) if node else {}
        bps = ast_fx.get("prefix_breakpoints") or []
        cw_ast = bool(ast_fx.get("cache_control_wired", False))

        raw_pairs = [(render_span_wire_prompt(sp, sort_json=False), render_span_wire_prompt(sp, sort_json=True)) for sp in sps]
        raw_pairs = [(r, sr) for r, sr in raw_pairs if r]
        # Exclude stub/error outlier calls (<120 chars) when real calls exist so static mass is accurate
        long_pairs = [(r, sr) for r, sr in raw_pairs if len(r) >= 120] or raw_pairs
        streams = [r for r, _ in long_pairs]
        sorted_streams = [sr for _, sr in long_pairs]

        if len(streams) >= 2:
            lcp_b = _common_byte_prefix(streams)
            lcp_tok = count_tokens(streams[0][:lcp_b])
            line_counts = Counter(ln.strip() for s in streams for ln in {x.strip() for x in s.splitlines() if x.strip()})
            min_shared = max(2, len(streams) // 2 + (len(streams) % 2)) if len(streams) >= 3 else 2
            static_mass = sum(count_tokens(ln) for ln, cnt in line_counts.items() if cnt >= min_shared)
            sorted_b = _common_byte_prefix(sorted_streams)
            lcp_sorted_tok = count_tokens(sorted_streams[0][:sorted_b]) if sorted_streams else lcp_tok
            non_det_json = lcp_sorted_tok > lcp_tok + 128
            cw_obs = any(bool(sp.cache_control_wired) for sp in sps) or cw_ast
            cached_avg = sum(sp.cached_tokens for sp in sps) / max(1, len(sps))
            first_line = streams[0][:lcp_b].count("\n") + 1
            div_snip = streams[0][lcp_b : lcp_b + 96].replace("\n", " ")
        elif node and node.prompt.system_prompt:
            sys_p = node.prompt.system_prompt
            static_mass = count_tokens(sys_p)
            lcp_b = node.prompt.static_prefix_chars or len(sys_p)
            lcp_tok = count_tokens(sys_p[:lcp_b])
            lcp_sorted_tok, non_det_json, cw_obs, cached_avg = lcp_tok, False, cw_ast, 0.0
            first_line = sys_p[:lcp_b].count("\n") + 1
            div_snip = sys_p[lcp_b : lcp_b + 96].replace("\n", " ")
        else:
            continue

        ratio = round(min(1.0, lcp_tok / max(1, static_mass)), 4) if static_mass > 0 else 1.0
        elig = round(min(100.0, (ratio * 75.0) + (25.0 if (cw_obs or cached_avg > 0) else 0.0)), 1)
        node_scores.append(elig)

        sabotaged = (static_mass >= 1024 and lcp_tok < 0.70 * static_mass) or non_det_json or bool(bps)
        if sabotaged:
            culprit = bps[0] if bps else {}
            gain_tok = max(128, int(max(static_mass, lcp_sorted_tok) - lcp_tok))
            findings.append(PrefixCacheFinding(
                finding_id=f"prefix_{nid}", node_id=nid,
                call_count=len(sps) or (stats.node_stats[nid].call_count if nid in stats.node_stats else 0),
                lcp_tokens=lcp_tok, lcp_bytes=lcp_b, static_mass_tokens=static_mass, lcp_ratio=ratio,
                prefix_eligibility_score=elig, first_divergence_byte=lcp_b, first_divergence_line=first_line,
                divergence_snippet=div_snip,
                ast_culprit_location=str(culprit.get("location") or (f"{node.source_file}:{node.start_line}" if node else "")),
                ast_culprit_expr=str(culprit.get("expr") or ("unsorted_json_keys" if non_det_json else "dynamic_slot_before_static")),
                non_deterministic_serialization=non_det_json, lcp_tokens_sorted=lcp_sorted_tok,
                cache_control_wired=cw_obs, observed_cached_tokens_avg=round(cached_avg, 1),
                recommended_split="Move dynamic slots & sorted JSON schemas below static system prefix + enable cache_control.",
                estimated_tokens_cacheable=gain_tok,
            ))

    return findings, (round(sum(node_scores) / max(1, len(node_scores)), 1) if node_scores else 100.0)


def dead_context_audit(
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
    pinned_ids: Optional[Set[str]] = None,
) -> Tuple[List[PromptBucketBreakdown], List[DeadContextFinding]]:
    """Lens 2: 6-bucket attribution + < 2% empirical utilization check for >= 150-token blocks."""
    pinned = pinned_ids or set()
    nmap = graph.node_map()
    by_node: Dict[str, List[PromptBucketBreakdown]] = defaultdict(list)
    blocks_by_key: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)

    for tr in traces:
        dn_idents = [_extract_identifiers(sp.output_payload) | _extract_identifiers(sp.tool_calls) | _extract_identifiers(sp.input_payload) for sp in tr.spans]
        for idx, sp in enumerate(tr.spans):
            bk, blks, _ = segment_span_into_buckets(sp, nmap.get(sp.node_id))
            by_node[sp.node_id].append(bk)
            union_after = set().union(*dn_idents[idx:]) if idx < len(dn_idents) else set()
            out_h = hashlib.sha1(json.dumps(sp.output_payload, sort_keys=True, default=str).encode()).hexdigest()[:8]
            for blk in blks:
                blocks_by_key[(sp.node_id, blk["block_id"])].append({**blk, "consumed": union_after, "out_hash": out_h})

    bucket_rows: List[PromptBucketBreakdown] = []
    for nid in sorted(set(nmap) | set(by_node)):
        rows = by_node.get(nid)
        if rows:
            c = len(rows)
            bucket_rows.append(PromptBucketBreakdown(
                node_id=nid, model_id=rows[0].model_id, call_count=c,
                static_instructions=int(sum(r.static_instructions for r in rows) / c),
                injected_schemas_or_tools=int(sum(r.injected_schemas_or_tools for r in rows) / c),
                retrieved_rag_or_evidence=int(sum(r.retrieved_rag_or_evidence for r in rows) / c),
                conversation_history=int(sum(r.conversation_history for r in rows) / c),
                runtime_data_or_tool_outputs=int(sum(r.runtime_data_or_tool_outputs for r in rows) / c),
                retry_feedback=int(sum(r.retry_feedback for r in rows) / c),
                total_tokens=int(sum(r.total_tokens for r in rows) / c),
            ))
        elif nid in nmap:
            n = nmap[nid]
            st, ut = count_tokens(n.prompt.system_prompt), count_tokens(n.prompt.user_prompt_template)
            bucket_rows.append(PromptBucketBreakdown(node_id=nid, model_id=n.model.model_id, static_instructions=st, runtime_data_or_tool_outputs=ut, total_tokens=st + ut))

    findings: List[DeadContextFinding] = []
    unused_tool_blocks: Dict[str, List[str]] = defaultdict(list)
    for (nid, blk_id), occs in blocks_by_key.items():
        if blk_id in pinned:
            continue
        avg_tok = int(sum(o["tokens"] for o in occs) / len(occs))
        if avg_tok < 150:
            continue
        blk_idents = _extract_identifiers(occs[0]["text"])
        mean_u = round(sum(len(blk_idents & o["consumed"]) / max(1, len(blk_idents)) for o in occs) / len(occs), 4)
        uniq_in = len({hashlib.sha1(o["text"].encode()).hexdigest()[:8] for o in occs})
        uniq_out = len({o["out_hash"] for o in occs})
        var_sens = round((uniq_out - 1) / max(1, len(occs) - 1), 3) if uniq_in > 1 and len(occs) > 1 else 0.0
        if mean_u < 0.02 and var_sens < 0.05:
            model_id = nmap[nid].model.model_id if nid in nmap else "openai/gpt-oss-120b"
            bk_name = str(occs[0]["bucket"])
            if bk_name == "injected_schemas_or_tools" and str(occs[0]["label"]).startswith("tool:"):
                unused_tool_blocks[nid].append(blk_id)
            guard = evaluate_cache_vs_prune(avg_tok, 512 if bk_name == "injected_schemas_or_tools" else 0, model_id)
            findings.append(DeadContextFinding(
                finding_id=f"dead_{hashlib.sha1(blk_id.encode()).hexdigest()[:10]}",
                block_id=blk_id, node_id=nid, bucket=bk_name, block_label=str(occs[0]["label"]),
                tokens=avg_tok, utilization_ratio=mean_u, output_variance_sensitivity=var_sens,
                cache_break_even_passed=guard["cache_break_even_passed"],
                recommended_strategy="static_strip" if guard["cache_break_even_passed"] else "cache_safe_suffix",
                overlapping_fields=sorted(blk_idents)[:8],
                rationale=f"Empirical overlap={mean_u*100:.2f}% (<2%) across {len(occs)} span(s) on '{occs[0]['label']}'.",
            ))
    for nid, tids in unused_tool_blocks.items():
        if len(tids) >= 3:
            for f in findings:
                if f.node_id == nid and f.block_label.startswith("tool:"):
                    f.recommended_strategy = "deferred_tool_loader"
    return bucket_rows, findings
