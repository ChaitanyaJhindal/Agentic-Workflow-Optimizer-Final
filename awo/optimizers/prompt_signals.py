"""
Engine 4 Multi-Task Trace Miner, TextGrad Upstream Credit Attribution & Redundancy Profiler (`<= 255L`).
Zero-LLM-token extraction covering JSON, tool-calling arg/schema errors, code/SQL tracebacks,
policy/validator rejections, decode verbosity, 6-gram/demo duplication, and GEPA anti-overfit entities.
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict, deque
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from awo.indexing.budget_packer import clip_on_line_boundary, minified_json
from awo.ir.models import ExecutionTrace, WorkflowGraph
from awo.optimizers.prompt_invariants import (
    extract_trace_sample_entities,
    tokenize_prompt_structure,
)

# Configurable engineering safety bound limiting reverse DAG blame hops (not a domain law).
MAX_CREDIT_HOPS_BOUND = 2

_CODE_ERROR_RE = re.compile(
    r"(?:Traceback \(most recent call last\)|SyntaxError|AssertionError|NameError|TypeError|"
    r"sqlite3\.\w+Error|SQL syntax|column ['\"`]?\w+['\"`]? does not exist|exit_code=[1-9]\d*)",
    re.IGNORECASE,
)
_TOOL_ERR_RE = re.compile(
    r"(?:tool_error|invalid arguments?|unknown tool|missing required parameter|schema mismatch)",
    re.IGNORECASE,
)
_REJECT_RE = re.compile(r"(?:reject|deny|block|disallowed|out_of_scope|validation fail)", re.IGNORECASE)
_TRANSIENT_ERR_RE = re.compile(r"(?:429|rate[\s_-]?limit|timeout|timed\s+out|502|503|504|connection\s+(?:reset|error)|overloaded|service\s+unavailable)", re.IGNORECASE)
_ENUM_LINE_RE = re.compile(r"\b(?:enum|one of|valid values|status(?:es)?)\s*[:=]\s*[\[\(]?[^\n]{4,100}", re.IGNORECASE)


def detect_redundancy_metrics(prompt_text: str) -> Dict[str, Any]:
    """Universal 0-token redundancy profiler (6-grams, repeated lines, duplicate enums & demos)."""
    if not prompt_text or not prompt_text.strip():
        return {"structural_defects": 0, "repeated_6grams": [], "repeated_lines": 0, "repeated_enums": 0, "duplicate_demos": 0}
    raw_lines = [re.sub(r"\s+", " ", ln.strip().lower()) for ln in prompt_text.splitlines() if len(ln.strip().split()) >= 5]
    line_counts = Counter(raw_lines)
    rep_lines = sum(c - 1 for c in line_counts.values() if c >= 2)

    words = [w.strip(".,;:!?\"'()[]{}").lower() for w in prompt_text.split()]
    words = [w for w in words if w]
    ng_counts: Counter = Counter(" ".join(words[i : i + 6]) for i in range(max(0, len(words) - 5)))
    rep_ngrams = [k for k, c in ng_counts.items() if c >= 2][:10]

    enums = [re.sub(r"\s+", " ", m.lower()) for m in _ENUM_LINE_RE.findall(prompt_text)]
    rep_enums = sum(c - 1 for c in Counter(enums).values() if c >= 2)

    secs = tokenize_prompt_structure(prompt_text)
    demos = [re.sub(r"\s+", " ", s.text.lower()).strip() for s in secs if s.kind == "demonstration"]
    dup_demos = sum(c - 1 for c in Counter(demos).values() if c >= 2)

    tot_defects = rep_lines + len(rep_ngrams) + rep_enums + dup_demos
    return {
        "structural_defects": int(tot_defects),
        "repeated_6grams": rep_ngrams,
        "repeated_lines": int(rep_lines),
        "repeated_enums": int(rep_enums),
        "duplicate_demos": int(dup_demos),
    }


def _collect_node_span_defects(
    node_id: str,
    traces: Sequence[ExecutionTrace],
    raw_prompt: str,
    required_fields: Sequence[str],
    declared_tools: Sequence[str],
    *,
    node_spans: Optional[Sequence[Any]] = None,
) -> Dict[str, Any]:
    calls = 0
    error_count = 0
    retry_count = 0
    transient_retries = 0
    json_failures = 0
    tool_call_failures = 0
    code_sandbox_failures = 0
    policy_rejections = 0
    comp_tokens: List[int] = []
    previews: List[str] = []
    seen_tags: Set[str] = set()
    dup_previews: List[str] = []
    entity_texts: List[str] = []

    low_p = raw_prompt.lower()
    has_non_json_task = bool(re.search(r"\b(?:sql|python|code|script|bash|query|prose|summary|essay)\b", low_p)) and "json" not in low_p
    expects_json = ("json" in low_p) or (bool(required_fields) and not has_non_json_task)
    decl_set = {str(t).strip().lower() for t in declared_tools if str(t).strip()}

    def _add_prev(tag: str, txt: str) -> None:
        if not txt:
            return
        entry = f"{tag}:{clip_on_line_boundary(txt, 140)}"
        if tag not in seen_tags and len(previews) < 6:
            seen_tags.add(tag)
            previews.append(entry)
        elif len(dup_previews) < 6 and entry not in previews and entry not in dup_previews:
            dup_previews.append(entry)

    spans_iter = node_spans if node_spans is not None else [sp for tr in traces for sp in tr.spans if sp.node_id == node_id]
    for sp in spans_iter:
        calls += 1
        if sp.completion_tokens > 0:
            comp_tokens.append(int(sp.completion_tokens))
        err_s = str(sp.error or "")
        if sp.attempt_index > 0:
            retry_count += 1
            if _TRANSIENT_ERR_RE.search(err_s):
                transient_retries += 1
            else:
                policy_rejections += 1
        out_s = json.dumps(sp.output_payload, ensure_ascii=False, default=str) if isinstance(sp.output_payload, (dict, list)) else str(sp.output_payload or "")
        comb_err_out = f"{err_s}\n{out_s}".strip()
        if err_s or sp.output_payload is not None:
            entity_texts.append(f"{err_s} {out_s[:300]}")
        if sp.input_payload is not None:
            entity_texts.append(str(sp.input_payload)[:300])

        if _CODE_ERROR_RE.search(comb_err_out):
            code_sandbox_failures += 1
            _add_prev("code_err", err_s or out_s)
        if sp.status != "ok" or err_s:
            error_count += 1
            if not _CODE_ERROR_RE.search(err_s):
                _add_prev("err", err_s or out_s)
        if (isinstance(sp.output_payload, dict) and sp.output_payload.get("approved") is False) or _REJECT_RE.search(str(sp.branch_label or "")):
            policy_rejections += 1
            _add_prev("policy_reject", out_s or str(sp.branch_label or ""))

        # Tool calling schema / argument inspection
        for tc in sp.tool_calls:
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            tname = str((fn or {}).get("name") or tc.get("name") or "").strip()
            raw_args = (fn or {}).get("arguments") if fn else tc.get("arguments")
            if not tname or (decl_set and tname.lower() not in decl_set):
                tool_call_failures += 1
                _add_prev("unknown_tool", tname or "<empty>")
            if isinstance(raw_args, str):
                try:
                    parsed_args = json.loads(raw_args)
                    if not isinstance(parsed_args, dict):
                        raise ValueError("args_not_dict")
                except Exception:
                    tool_call_failures += 1
                    _add_prev("tool_args", raw_args)
        if _TOOL_ERR_RE.search(comb_err_out):
            tool_call_failures += 1
            _add_prev("tool_err", err_s or out_s)

        if expects_json and sp.output_payload is not None and not isinstance(sp.output_payload, (dict, list)):
            s_out = str(sp.output_payload).strip()
            try:
                parsed = json.loads(s_out)
                if not isinstance(parsed, (dict, list)):
                    raise ValueError("not_json_container")
            except Exception:
                json_failures += 1
                _add_prev("non_json", s_out)

    med_ct = sorted(comp_tokens)[len(comp_tokens) // 2] if comp_tokens else 0
    mean_ct = (sum(comp_tokens) / len(comp_tokens)) if comp_tokens else 0.0
    p95_ct = sorted(comp_tokens)[min(len(comp_tokens) - 1, int(0.95 * len(comp_tokens)))] if comp_tokens else 0
    verbose_outliers = sum(1 for c in comp_tokens if med_ct > 0 and c > 2 * med_ct) if len(comp_tokens) >= 4 else 0

    merged_previews = (previews + dup_previews)[:6]
    return {
        "calls": calls,
        "error_count": error_count,
        "retry_count": retry_count,
        "transient_retries": transient_retries,
        "json_failures": json_failures,
        "tool_call_failures": tool_call_failures,
        "code_sandbox_failures": code_sandbox_failures,
        "policy_rejections": policy_rejections,
        "verbose_outliers": verbose_outliers,
        "mean_completion_tokens": round(mean_ct, 2),
        "median_completion_tokens": int(med_ct),
        "p95_completion_tokens": int(p95_ct),
        "sample_failures": merged_previews,
        "sample_entities": extract_trace_sample_entities(entity_texts),
    }


def precompute_all_node_defects(
    graph: Optional[WorkflowGraph],
    traces: Sequence[ExecutionTrace],
) -> Dict[str, Dict[str, Any]]:
    """Aggregate per-node trace defects in a single `O(|spans|)` pass across the DAG."""
    if graph is None or not traces:
        return {}
    spans_by_node: Dict[str, List[Any]] = defaultdict(list)
    for tr in traces:
        for sp in tr.spans:
            spans_by_node[sp.node_id].append(sp)
    return {
        n.node_id: _collect_node_span_defects(
            n.node_id,
            traces,
            n.prompt.system_prompt or "",
            list(n.output_fields) + list(n.prompt.output_schema_fields),
            [t.name for t in n.tools],
            node_spans=spans_by_node.get(n.node_id, ()),
        )
        for n in graph.nodes
    }


def propagate_upstream_credit(
    node_id: str,
    graph: Optional[WorkflowGraph],
    all_node_defects: Dict[str, Dict[str, Any]],
    *,
    max_credit_hops: int = MAX_CREDIT_HOPS_BOUND,
) -> List[Dict[str, Any]]:
    """TextGrad / Trace backward credit assignment from downstream failures/gates to upstream producer."""
    if graph is None or max_credit_hops <= 0:
        return []
    nmap = graph.node_map()
    src_node = nmap.get(node_id)
    if src_node is None:
        return []
    src_fields = set(src_node.output_fields) | set(src_node.prompt.output_schema_fields)
    fwd: Dict[str, List[Tuple[str, Set[str]]]] = defaultdict(list)
    for e in graph.edges:
        fwd[e.source_node].append((e.target_node, set(e.fields_consumed) | set(e.fields_passed)))

    notes: List[Dict[str, Any]] = []
    seen_dst: Set[str] = {node_id}
    queue: deque[Tuple[str, int, Set[str]]] = deque([(node_id, 0, set(src_fields))])
    while queue:
        cur, hop, carried = queue.popleft()
        if hop >= max_credit_hops:
            continue
        for dst, edge_fields in fwd.get(cur, []):
            if dst in seen_dst or dst not in nmap:
                continue
            seen_dst.add(dst)
            dst_n = nmap[dst]
            dst_def = all_node_defects.get(dst) or {}
            dst_fail = (
                dst_def.get("json_failures", 0)
                + dst_def.get("tool_call_failures", 0)
                + dst_def.get("code_sandbox_failures", 0)
                + dst_def.get("policy_rejections", 0)
                + dst_def.get("error_count", 0)
            )
            dst_inputs = set(dst_n.input_fields) | edge_fields
            shared = sorted((carried & dst_inputs) or (src_fields & dst_inputs))
            if dst_fail > 0 and (shared or hop == 0 or dst_n.is_validation_gate):
                cats = [
                    k for k in ("json", "tool", "code", "policy")
                    if dst_def.get(
                        {"json": "json_failures", "tool": "tool_call_failures", "code": "code_sandbox_failures", "policy": "policy_rejections"}[k],
                        0,
                    ) > 0
                ] or (["policy"] if dst_def.get("error_count", 0) > 0 else [])
                notes.append({
                    "target_node": dst,
                    "hops": hop + 1,
                    "defect_categories": cats,
                    "shared_fields": shared[:6],
                    "error_preview": (dst_def.get("sample_failures") or [""])[0],
                })
            next_carried = (carried & dst_inputs) | set(dst_n.output_fields)
            queue.append((dst, hop + 1, next_carried))
    return notes[:4]


def extract_trace_reflection_signals(
    node_id: str,
    traces: Sequence[ExecutionTrace],
    raw_prompt: str,
    required_fields: Sequence[str],
    *,
    graph: Optional[WorkflowGraph] = None,
    declared_tools: Sequence[str] = (),
    max_credit_hops: int = MAX_CREDIT_HOPS_BOUND,
    precomputed_all_defects: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Mine multi-task trace signals, upstream backward credit & redundancy cleanly into <=2k card."""
    all_defs = precomputed_all_defects if precomputed_all_defects is not None else (
        precompute_all_node_defects(graph, traces) if (graph is not None and traces) else {}
    )
    if node_id in all_defs:
        base = dict(all_defs[node_id])
    else:
        base = _collect_node_span_defects(node_id, traces, raw_prompt, required_fields, declared_tools)
    red = detect_redundancy_metrics(raw_prompt)

    upstream_notes: List[Dict[str, Any]] = []
    if graph is not None and all_defs:
        upstream_notes = propagate_upstream_credit(node_id, graph, all_defs, max_credit_hops=max_credit_hops)

    defect_classes: List[str] = []
    if base["json_failures"] > 0:
        defect_classes.append("json")
    if base["tool_call_failures"] > 0:
        defect_classes.append("tool")
    if base["code_sandbox_failures"] > 0:
        defect_classes.append("code")
    if base["policy_rejections"] > 0 or base["error_count"] > 0:
        defect_classes.append("policy")
    if upstream_notes:
        defect_classes.append("upstream_credit")

    sig_total = (
        base["error_count"]
        + base["retry_count"]
        + base["json_failures"]
        + base["tool_call_failures"]
        + base["code_sandbox_failures"]
        + base["policy_rejections"]
        + base["verbose_outliers"]
        + len(upstream_notes)
    )
    card = clip_on_line_boundary(
        minified_json({
            "node_id": node_id,
            "calls": base["calls"],
            "error_count": base["error_count"],
            "retry_count": base["retry_count"],
            "json_failures": base["json_failures"],
            "tool_call_failures": base["tool_call_failures"],
            "code_sandbox_failures": base["code_sandbox_failures"],
            "policy_rejections": base["policy_rejections"],
            "mean_completion_tokens": base["mean_completion_tokens"],
            "verbose_outliers": base["verbose_outliers"],
            "required_fields": list(required_fields)[:12],
            "upstream_credit_notes": upstream_notes,
            "sample_failures": base["sample_failures"],
        }),
        2000,
    )
    return {
        **base,
        "required_fields": list(required_fields)[:12],
        "redundancy_signals": red,
        "structural_defects": red["structural_defects"],
        "upstream_credit_notes": upstream_notes,
        "defect_classes_observed": defect_classes,
        "signal_total": sig_total,
        "feedback_card": card,
    }
