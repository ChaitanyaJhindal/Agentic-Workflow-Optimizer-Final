"""
Engine 7 Neutral MCP Context Probes, Hydrators & IP-Safe Directive Translators.
Runs local zero-raw-trace forensic aggregation in the client workspace and converts
context findings into neutral sandbox instructions with zero internal IP terms.
"""

from __future__ import annotations

from typing import Any, Dict, List

from awo.ir.models import ExecutionTrace, OptimizationCandidate, SpanRecord, WorkflowGraph
from awo.mcp.loop_models import TelemetrySubmission

CONTEXT_FORENSIC_PROBE_SNIPPET = """import datetime, glob, hashlib, json, re, statistics
from collections import defaultdict
_num = lambda v: float(v) if isinstance(v, (int, float)) else 0.0
_noise_re = re.compile(r"(?:\\{[\\s\\S]{80,}?\\}|^\\|[^\\n]+\\|\\s*$|Traceback \\(most recent)", re.MULTILINE)
files = sorted(glob.glob("**/*trace*.jsonl", recursive=True) + glob.glob("**/*trace*.json", recursive=True))[:100]
stats = defaultdict(lambda: {"lat": [], "pt": [], "ct": [], "cost": [], "cache": [], "errs": 0, "tool_errs": 0, "passes": 0, "prompts": set(), "outs": set(), "models": set(), "streams": [], "turns": defaultdict(list), "retries": 0, "idem": 0, "seen_io": set(), "branches": defaultdict(int), "noise": []})
fstats = defaultdict(list)
t_cnt, ok_cnt = 0, 0
_reject_toks = ("reject", "deny", "block", "fail", "error")
def _p_ns(val):
    if val is None or isinstance(val, bool) or val == "": return 0
    if isinstance(val, (int, float)): num = float(val)
    else:
        try: num = float(str(val).strip())
        except Exception:
            try:
                s = str(val).strip()
                dt = datetime.datetime.fromisoformat(s[:-1] + "+00:00" if s.endswith("Z") else s)
                if dt.tzinfo is None: dt = dt.replace(tzinfo=datetime.timezone.utc)
                return max(0, int(dt.timestamp() * 1_000_000_000))
            except Exception: return 0
    if num <= 0: return 0
    if num >= 1e17: return int(num)
    if num >= 1e14: return int(num * 1000)
    if num >= 1e11: return int(num * 1_000_000)
    return int(num * 1_000_000_000)
def _ts_ns(sp):
    s_v = next((sp[k] for k in ("start_time_ns", "startTimeUnixNano", "start_ns", "start_time", "started_at", "start_ts") if sp.get(k) not in (None, "")), None)
    e_v = next((sp[k] for k in ("end_time_ns", "endTimeUnixNano", "end_ns", "end_time", "ended_at", "completed_at", "end_ts") if sp.get(k) not in (None, "")), None)
    s_ns, e_ns = _p_ns(s_v), _p_ns(e_v)
    if s_ns == 0 and e_ns == 0:
        os_ = next((sp[k] for k in ("start_offset_ms", "start_ms") if sp.get(k) is not None), None)
        oe_ = next((sp[k] for k in ("end_offset_ms", "end_ms") if sp.get(k) is not None), None)
        if isinstance(os_, (int, float)) and os_ >= 0: s_ns = int((1000.0 + float(os_)) * 1_000_000)
        if isinstance(oe_, (int, float)) and oe_ >= 0: e_ns = int((1000.0 + float(oe_)) * 1_000_000)
    return (s_ns, e_ns) if (s_ns > 0 and e_ns > s_ns) else (0, 0)
ov_ratios, pair_ovs = [], defaultdict(list)
for fp in files:
    try:
        raw = open(fp, encoding="utf-8", errors="replace").read().strip()
        docs = [json.loads(l) for l in raw.splitlines() if l.strip()] if fp.endswith(".jsonl") else ([json.loads(raw)] if raw.startswith("{") else json.loads(raw))
    except Exception:
        continue
    for d in (docs if isinstance(docs, list) else [docs]):
        if not isinstance(d, dict):
            continue
        t_cnt += 1
        if str(d.get("status", "ok")).lower() in ("ok", "success", "completed"):
            ok_cnt += 1
        iv_list = []
        for sp in (d.get("agent_executions") or d.get("spans") or [d]):
            if not isinstance(sp, dict):
                continue
            nid = str(sp.get("agent_id") or sp.get("node_id") or "step")
            b = stats[nid]
            b["lat"].append(_num(sp.get("latency_ms")) or _num(sp.get("duration_seconds")) * 1000.0)
            pt = _num(sp.get("prompt_tokens") or sp.get("input_tokens"))
            b["pt"].append(pt)
            b["ct"].append(_num(sp.get("completion_tokens") or sp.get("output_tokens")))
            b["cost"].append(_num(sp.get("estimated_cost_usd") or sp.get("cost_usd")))
            b["cache"].append(_num(sp.get("cached_tokens")))
            is_err = bool(sp.get("error") or str(sp.get("status", "")).lower() == "error")
            if is_err:
                b["errs"] += 1
            for tc in (sp.get("tool_calls") or []):
                if isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
                    args = (fn or {}).get("arguments")
                    if isinstance(args, str):
                        try:
                            json.loads(args)
                        except Exception:
                            b["tool_errs"] += 1
            s_ns, e_ns = _ts_ns(sp)
            if s_ns > 0 and e_ns > s_ns:
                iv_list.append((nid, s_ns, e_ns))
            p_raw = str(sp.get("prompt_text") or sp.get("input") or "")
            if not p_raw and isinstance(sp.get("messages"), list):
                p_raw = "\\n".join(str(m.get("content") or "") for m in sp["messages"] if isinstance(m, dict))
            b["prompts"].add(p_raw[:300])
            if p_raw:
                b["streams"].append(p_raw)
                nh = sum(len(x) for x in _noise_re.findall(p_raw))
                b["noise"].append(min(1.0, nh / max(1, len(p_raw))))
            out_v = sp.get("output") if sp.get("output") is not None else sp.get("output_payload")
            out_s = str(out_v or "")
            if not is_err and not any(rt in out_s.lower() for rt in _reject_toks) and not any(rt in str(sp.get("branch_label") or "").lower() for rt in _reject_toks):
                b["passes"] += 1
            b["outs"].add(out_s[:300])
            if sp.get("model") or sp.get("model_id"):
                b["models"].add(str(sp.get("model") or sp.get("model_id")))
            sess = sp.get("session_id") or d.get("session_id")
            if sess is not None and sp.get("turn_index") is not None:
                b["turns"][str(sess)].append((int(sp["turn_index"]), pt))
            att = int(sp.get("attempt_index") or 0)
            if att > 0:
                b["retries"] += 1
                sig = hashlib.sha1((p_raw[:200] + str(out_v)[:200]).encode()).hexdigest()[:12]
                if sig in b["seen_io"]:
                    b["idem"] += 1
                b["seen_io"].add(sig)
            bl = sp.get("branch_label") or d.get("branch_label")
            if bl:
                b["branches"][str(bl)] += 1
            if isinstance(out_v, dict):
                for fk, fv in out_v.items():
                    fstats[(nid, str(fk))].append(len(json.dumps(fv, default=str).encode("utf-8")))
        for i in range(len(iv_list)):
            for j in range(i + 1, len(iv_list)):
                if iv_list[i][0] != iv_list[j][0]:
                    inter = max(0, min(iv_list[i][2], iv_list[j][2]) - max(iv_list[i][1], iv_list[j][1]))
                    den = max(1, min(iv_list[i][2] - iv_list[i][1], iv_list[j][2] - iv_list[j][1]))
                    ov = min(1.0, inter / den)
                    ov_ratios.append(ov)
                    a, b = iv_list[i][0], iv_list[j][0]
                    pair_ovs[f"{min(a, b)}||{max(a, b)}"].append(ov)
def _lcp(arr):
    if len(arr) < 2:
        return len(arr[0]) // 4 if arr else 0
    s0, lim = arr[0], min(len(x) for x in arr)
    i = 0
    while i < lim and all(x[i] == s0[i] for x in arr[1:]):
        i += 1
    return i // 4
_pct = lambda arr, q: sorted(arr)[int(q * (len(arr) - 1))] if arr else 0.0
nodes = []
for k, v in stats.items():
    nodes.append({"node_id": k, "call_count": len(v["lat"]), "mean_latency_ms": statistics.mean(v["lat"]) if v["lat"] else 0.0, "p50_latency_ms": _pct(v["lat"], 0.5), "p95_latency_ms": _pct(v["lat"], 0.95), "mean_prompt_tokens": statistics.mean(v["pt"]) if v["pt"] else 0.0, "mean_completion_tokens": statistics.mean(v["ct"]) if v["ct"] else 0.0, "mean_cost_usd": statistics.mean(v["cost"]) if v["cost"] else 0.0, "cached_tokens_avg": statistics.mean(v["cache"]) if v["cache"] else 0.0, "error_count": v["errs"], "unique_prompt_count": len(v["prompts"]), "unique_output_count": len(v["outs"]), "observed_models": sorted(v["models"]), "context_forensics": {"lcp_tokens_est": _lcp(v["streams"]), "noise_ratio_avg": round(statistics.mean(v["noise"]), 3) if v["noise"] else 0.0, "retry_count": v["retries"], "idempotent_repeats": v["idem"], "branch_counts": dict(v["branches"]), "session_turn_counts": {sk: len(tv) for sk, tv in v["turns"].items()}, "pass_count": v["passes"], "total_count": len(v["lat"]), "tool_errors": v["tool_errs"], "p50_completion_tokens": _pct(v["ct"], 0.5), "p95_completion_tokens": _pct(v["ct"], 0.95)}})
field_stats = [{"node_id": nid, "field_name": fn, "avg_bytes": round(statistics.mean(sz), 1), "max_bytes": max(sz)} for (nid, fn), sz in fstats.items() if max(sz) >= 512]
global_cf = {}
if ov_ratios: global_cf["telemetry_overlap_ratio"] = round(statistics.mean(ov_ratios), 3)
if pair_ovs: global_cf["pair_overlaps"] = {pk: round(statistics.mean(vals), 3) for pk, vals in pair_ovs.items()}
print(json.dumps({"telemetry_source": "aggregated_by_script" if t_cnt else "no_traces_available", "trace_count": t_cnt, "successful_traces": ok_cnt, "nodes": nodes, "field_stats": field_stats, "context_forensics": global_cf}, indent=2))"""


def translate_context_candidate_to_directive(cand: OptimizationCandidate, base: Dict[str, Any]) -> Dict[str, Any]:
    """Translate an Engine 7 finding into a neutral, IP-safe client coding instruction."""
    specs = [dict(s) for s in (cand.codemod_specs or []) if isinstance(s, dict)]
    first = specs[0] if specs else {}
    stype = str(first.get("type") or "")

    if stype == "stabilize_prompt_prefix_split":
        base.update({
            "action_type": "stabilize_prompt_prefix_split",
            "divergence_line": first.get("divergence_line"),
            "instruction": (
                f"Separate static prompt/tool definitions from dynamic per-request variables on {cand.target_nodes}, "
                "placing dynamic content at the tail message and sorting serialized JSON keys deterministically."
            ),
        })
    elif stype == "strip_dead_context_blocks":
        base.update({
            "action_type": "prune_unused_prompt_sections",
            "strategy": first.get("strategy", "static_strip"),
            "instruction": (
                f"Remove or defer unreferenced prompt sections/tool schemas on {cand.target_nodes} "
                "using minimal dynamic lookup or tail placement while keeping core instructions intact."
            ),
        })
    elif stype == "apply_context_window_compaction":
        base.update({
            "action_type": "compact_history_preserving_errors",
            "instruction": (
                f"Trim or replace stale verbose tool/history payloads older than recent turns on {cand.target_nodes} "
                "with compact structured stubs while preserving error records and ensuring compaction triggers before turn eviction."
            ),
        })
    elif stype == "narrow_retry_target":
        base.update({
            "action_type": "narrow_retry_target",
            "recommended_target": first.get("recommended_target"),
            "blind_validator": first.get("blind_validator"),
            "instruction": (
                f"Route retry fallback on {first.get('failing_node')} directly to '{first.get('recommended_target')}' "
                "so upstream steps are not re-executed, and include concrete failure feedback on retries."
            ),
        })
    elif stype == "scope_branch_context":
        base.update({
            "action_type": "scope_branch_context",
            "section_id": first.get("section_id"),
            "zero_branches": first.get("zero_branches", []),
            "instruction": (
                f"Restrict optional section '{first.get('section_id')}' on {cand.target_nodes} so it is omitted "
                f"for branches {first.get('zero_branches', [])} without destabilizing the static prefix."
            ),
        })
    else:
        base.update({
            "action_type": "deduplicate_guarded_prompt_rules",
            "instruction": (
                f"Condense or remove prompt rules on {cand.target_nodes} that are already strictly enforced by schema validators or try/except guards."
            ),
        })
    return base


def hydrate_context_forensics(
    telemetry: TelemetrySubmission,
    graph: WorkflowGraph,
    traces: List[ExecutionTrace],
) -> None:
    """Attach neutral local probe metrics from MCP TelemetrySubmission onto WorkflowGraph nodes & spans."""
    nmap = graph.node_map()
    if telemetry.context_forensics:
        for n in graph.nodes:
            n.metadata.setdefault("context_forensics", {}).update(dict(telemetry.context_forensics))
    for nt in telemetry.nodes:
        if nt.context_forensics and nt.node_id in nmap:
            nmap[nt.node_id].metadata.setdefault("context_forensics", {}).update(dict(nt.context_forensics))
    if traces:
        first_sp: SpanRecord = traces[0].spans[0] if traces[0].spans else None  # type: ignore[assignment]
        if first_sp is not None and telemetry.context_forensics.get("session_id"):
            first_sp.session_id = str(telemetry.context_forensics["session_id"])
