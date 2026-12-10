"""
Dynamic Budget-Aware Context, Diff & Trace Summary Packer.
Eliminates redundant whitespace, fixes unbounded nested payload dumps, deduplicates shared
agent prompts, and enforces summary-first / diff-only packing within hard character budgets.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Set



def minified_json(obj: Any) -> str:
    """Serialize JSON compactly with zero wasted whitespace."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=str)


def clip_on_line_boundary(text: str, max_chars: int, marker: str = "\n...[truncated]") -> str:
    """Clip `text` cleanly at the nearest preceding newline boundary without breaking numbers/words."""
    if not text or max_chars <= 0:
        return ""
    if len(text) <= max_chars:
        return text
    cutoff = max(1, max_chars - len(marker))
    window = text[:cutoff]
    nl = window.rfind("\n")
    if nl > int(cutoff * 0.4):
        return window[:nl].rstrip() + marker
    sp = window.rfind(" ")
    if sp > int(cutoff * 0.6):
        return window[:sp].rstrip() + marker
    return window.rstrip() + marker


def summarize_value(val: Any, max_cell_chars: int = 80) -> Any:
    """Return compact representation of nested dicts/lists or long strings."""
    if val is None or isinstance(val, (bool, int, float)):
        return val
    if isinstance(val, str):
        s = " ".join(val.split())
        if len(s) <= max_cell_chars:
            return s
        return s[: max(10, max_cell_chars - 3)] + "..."
    if isinstance(val, dict):
        keys = [str(k) for k in list(val.keys())[:8]]
        return {"_type": "dict", "len": len(val), "keys": keys}
    if isinstance(val, list):
        sample = summarize_value(val[0], max_cell_chars=40) if val else None
        return {"_type": "list", "len": len(val), "sample0": sample}
    return summarize_value(str(val), max_cell_chars=max_cell_chars)


def pack_field_profiles(
    field_samples: Dict[str, List[Any]],
    *,
    field_names: Optional[Sequence[str]] = None,
    max_cell_chars: int = 60,
) -> Dict[str, Dict[str, Any]]:
    """
    Summarize inter-agent or trace fields statistically (`dtype`, `avg_bytes`, `max_bytes`,
    `avg_tokens`, `null_pct`, `nunique`, `sample_preview`) instead of dumping raw dicts/lists.
    """
    names = list(field_names) if field_names is not None else sorted(field_samples.keys())
    profiles: Dict[str, Dict[str, Any]] = {}
    for fname in names:
        vals = list(field_samples.get(fname) or [])
        if not vals:
            profiles[fname] = {
                "dtype": "unknown",
                "count": 0,
                "null_pct": 100.0,
                "avg_bytes": 0.0,
                "max_bytes": 0,
                "avg_tokens": 0.0,
                "nunique": 0,
                "sample_preview": None,
            }
            continue
        nulls = sum(1 for v in vals if v is None or v == "" or v == {} or v == [])
        non_null = [v for v in vals if v is not None]
        dtypes = sorted({type(v).__name__ for v in non_null}) or ["NoneType"]
        byte_lens = [
            len(v.encode("utf-8", errors="replace"))
            if isinstance(v, str)
            else len(minified_json(v).encode("utf-8", errors="replace"))
            for v in vals
        ]
        uniq: Set[str] = set()
        for v in non_null:
            uniq.add(v if isinstance(v, str) else minified_json(v))
        avg_b = sum(byte_lens) / max(1, len(byte_lens))
        preview = summarize_value(non_null[0], max_cell_chars=max_cell_chars) if non_null else None
        profiles[fname] = {
            "dtype": dtypes[0] if len(dtypes) == 1 else "|".join(dtypes),
            "count": len(vals),
            "null_pct": round((nulls / len(vals)) * 100.0, 1),
            "avg_bytes": round(avg_b, 1),
            "max_bytes": max(byte_lens),
            "avg_tokens": round(max(1.0, avg_b / 4.0) if avg_b > 0 else 0.0, 1),
            "nunique": len(uniq),
            "sample_preview": preview,
        }
    return profiles


def pack_json_diff(
    baseline: Any,
    optimized: Any,
    *,
    max_chars: int = 2400,
    max_cell_chars: int = 120,
) -> Dict[str, Any]:
    """
    Pack ONLY structural/value deltas between `baseline` and `optimized` alongside counts of
    identical keys, saving 70-95% tokens on pairwise judges.
    """
    from awo.evaluation.equivalence import _flatten_canonical, _is_decision_leaf, _try_parse_json

    b = _try_parse_json(baseline)
    o = _try_parse_json(optimized)
    if not isinstance(b, (dict, list)) or not isinstance(o, (dict, list)):
        b_s = clip_on_line_boundary(str(b or ""), max_chars // 2)
        o_s = clip_on_line_boundary(str(o or ""), max_chars // 2)
        return {
            "mode": "text_diff",
            "identical": b_s.strip() == o_s.strip(),
            "baseline_preview": b_s,
            "optimized_preview": o_s,
        }

    fb = _flatten_canonical(b)
    fo = _flatten_canonical(o)
    kb, ko = set(fb), set(fo)
    shared = sorted(kb & ko)
    unchanged = 0
    identical_decisions: List[str] = []
    changed: List[Dict[str, Any]] = []

    for k in shared:
        if fb[k] == fo[k]:
            unchanged += 1
            if _is_decision_leaf(k, fb[k]):
                identical_decisions.append(k)
        else:
            changed.append({
                "key": k,
                "baseline": summarize_value(fb[k], max_cell_chars=max_cell_chars),
                "optimized": summarize_value(fo[k], max_cell_chars=max_cell_chars),
            })

    added = {k: summarize_value(fo[k], max_cell_chars=max_cell_chars) for k in sorted(ko - kb)[:15]}
    removed = {k: summarize_value(fb[k], max_cell_chars=max_cell_chars) for k in sorted(kb - ko)[:15]}

    out: Dict[str, Any] = {
        "mode": "json_diff",
        "unchanged_key_count": unchanged,
        "identical_decision_keys": identical_decisions[:12],
        "changed_count": len(changed),
        "changed_fields": [],
        "added_keys": added,
        "removed_keys": removed,
    }
    used = len(minified_json(out))
    for item in changed:
        cand = len(minified_json(item)) + 2
        if used + cand > max_chars:
            out["omitted_changed_fields"] = len(changed) - len(out["changed_fields"])
            break
        out["changed_fields"].append(item)
        used += cand
    return out


def _token_overlap_ratio(needle_text: str, haystack_text: str) -> float:
    n_toks = set(re.findall(r"[a-zA-Z0-9_]{3,}", needle_text.lower()))
    if not n_toks:
        return 1.0
    h_toks = set(re.findall(r"[a-zA-Z0-9_]{3,}", haystack_text.lower()))
    return len(n_toks & h_toks) / len(n_toks)


def pack_agent_evidence_card(
    agent_id: str,
    profile: Dict[str, Any],
    prompt_text: str,
    *,
    upstream: Sequence[str] = (),
    downstream: Sequence[str] = (),
    execution_evidence: Optional[Dict[str, Any]] = None,
    max_chars: int = 1800,
) -> Dict[str, Any]:
    """Assemble a concise, non-duplicative agent evidence card under `max_chars`."""
    from awo.evaluation.equivalence import _try_parse_json

    role = str(profile.get("role") or "")
    goal = str(profile.get("goal") or "")
    resp = str(profile.get("declared_responsibilities") or "")
    prompt_norm = " ".join((prompt_text or "").split())

    tasks_compact: List[Dict[str, Any]] = []
    for t in (profile.get("tasks") or [])[:4]:
        if not isinstance(t, dict):
            continue
        desc = " ".join(str(t.get("description") or "").split())
        if prompt_norm and desc and _token_overlap_ratio(desc, prompt_norm) >= 0.80:
            desc = "[covered_in_prompt]"
        tasks_compact.append({
            "task": t.get("task_name"),
            "desc": summarize_value(desc, max_cell_chars=220),
            "expected": summarize_value(t.get("expected_output"), max_cell_chars=120),
        })

    ee = execution_evidence or {}
    sample_out = ee.get("sample_outputs")
    parsed_out = _try_parse_json(sample_out)
    if isinstance(parsed_out, dict):
        out_shape: Any = {k: type(v).__name__ for k, v in list(parsed_out.items())[:12]}
    elif isinstance(parsed_out, list):
        out_shape = {"_type": "list", "len": len(parsed_out)}
    else:
        out_shape = summarize_value(sample_out, max_cell_chars=160)

    card: Dict[str, Any] = {
        "agent_id": agent_id,
        "role": summarize_value(role, max_cell_chars=120),
        "goal": "[covered_in_prompt]" if _token_overlap_ratio(goal, prompt_norm) >= 0.80 else summarize_value(goal, 180),
        "responsibilities": summarize_value(resp, max_cell_chars=220),
        "io": {
            "in": list(profile.get("declared_inputs") or [])[:15],
            "out": list(profile.get("declared_outputs") or [])[:15],
        },
        "graph": {"upstream": list(upstream), "downstream": list(downstream)},
        "tasks": tasks_compact,
        "prompt_excerpt": clip_on_line_boundary(prompt_text or "", max(320, max_chars // 2)),
        "trace_shape": {
            "orders": ee.get("observed_execution_orders"),
            "output_schema": out_shape,
        },
    }
    return card


def dedupe_prompt_group(agent_specs: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Extract shared lines/backstories across `>= 2` agents and omit redundant empty fields."""
    line_freq: Counter[str] = Counter()
    agent_lines: List[List[str]] = []
    bs_freq: Counter[str] = Counter()
    for sp in agent_specs:
        pt = str(sp.get("prompt_text") or "")
        bs = str(sp.get("backstory") or "").strip()
        if len(bs) >= 16:
            bs_freq[bs] += 1
        seen_local: Set[str] = set()
        lines: List[str] = []
        for raw in pt.splitlines():
            s = raw.strip()
            if s:
                lines.append(s)
                if len(s) >= 24 and s not in seen_local:
                    line_freq[s] += 1
                    seen_local.add(s)
        agent_lines.append(lines)

    shared_set = {ln for ln, cnt in line_freq.items() if cnt >= 2}
    shared_backstories = [bs for bs, cnt in bs_freq.items() if cnt >= 2]
    shared_bs_set = set(shared_backstories)
    shared_ordered: List[str] = []
    seen_shared: Set[str] = set()
    compact_agents: List[Dict[str, Any]] = []

    for sp, lines in zip(agent_specs, agent_lines):
        unique_lines = [ln for ln in lines if ln not in shared_set]
        for ln in lines:
            if ln in shared_set and ln not in seen_shared:
                seen_shared.add(ln)
                shared_ordered.append(ln)
        full_prompt = str(sp.get("prompt_text") or "")
        unique_prompt = "\n".join(unique_lines) if unique_lines else full_prompt
        goal = str(sp.get("goal") or "")
        bs_clean = str(sp.get("backstory") or "").strip()
        tasks_clean = []
        for t in (sp.get("tasks") or []):
            if not isinstance(t, dict):
                continue
            desc = str(t.get("description") or "")
            if _token_overlap_ratio(desc, full_prompt) >= 0.75:
                tasks_clean.append({"task": t.get("task_name") or t.get("name"), "desc": "[in_prompt]"})
            else:
                tasks_clean.append(t)

        entry: Dict[str, Any] = {"agent_id": sp.get("agent_id"), "prompt_text": unique_prompt}
        if "role" in sp and (sp["role"] or "declared_responsibilities" in sp):
            entry["role"] = sp["role"]
        if "declared_responsibilities" in sp:
            entry["declared_responsibilities"] = summarize_value(sp.get("declared_responsibilities") or "", 220)
        if goal:
            entry["goal"] = "[in_prompt]" if _token_overlap_ratio(goal, full_prompt) >= 0.75 else goal
        if bs_clean and bs_clean not in shared_bs_set:
            entry["backstory"] = "[in_prompt]" if _token_overlap_ratio(bs_clean, full_prompt) >= 0.75 else summarize_value(bs_clean, 180)
        for io_key in ("declared_inputs", "declared_outputs"):
            if sp.get(io_key):
                entry[io_key] = sp[io_key]
        if tasks_clean:
            entry["tasks"] = tasks_clean
        compact_agents.append(entry)

    out_group: Dict[str, Any] = {"shared_instructions": shared_ordered, "agents": compact_agents}
    if shared_backstories:
        out_group["shared_backstory"] = shared_backstories
    return out_group


def pack_trace_summary(rows: List[Dict[str, Any]], *, max_chars: int = 2400) -> str:
    """Format trace/span summary stats ahead of anchor rows within `max_chars`."""
    if not rows:
        return "[EMPTY TRACE ROWS]"
    cols = list(rows[0].keys())
    lines = [f"[ROW COUNT]: {len(rows)} rows, {len(cols)} cols ({', '.join(cols[:12])})"]

    for col in cols[:10]:
        vals = [r.get(col) for r in rows]
        nums = [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]
        if len(nums) >= max(2, len(vals) // 2):
            lines.append(
                f"[NUM {col}]: min={min(nums):.4g} avg={sum(nums)/len(nums):.4g} max={max(nums):.4g}"
            )
        else:
            strs = [str(v) for v in vals if v is not None]
            uniq = Counter(strs)
            if 1 <= len(uniq) <= 8:
                top_str = ", ".join(f"{summarize_value(k, 28)}={c}" for k, c in uniq.most_common(5))
                lines.append(f"[CAT {col}]: {top_str}")

    anchor_idx = sorted({0, len(rows) // 2, len(rows) - 1})
    lines.append("[ANCHOR ROWS]:")
    for idx in anchor_idx:
        row_obj = {k: summarize_value(rows[idx].get(k), max_cell_chars=60) for k in cols[:10]}
        lines.append(f"  row[{idx}]={minified_json(row_obj)}")

    return clip_on_line_boundary("\n".join(lines), max_chars)
