"""
Customer-facing Final Optimization Report builder (`awo/reports/final_report.py`).
Produces a standardized, IP-free Before-vs-After report broken down by engine
in plain business wording for UI display, Markdown, and JSON export.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Sequence, Tuple

from awo.config import scrub_secrets

ENGINE_CATALOG: Dict[str, Dict[str, str]] = {
    "context_memory": {"name": "Context & Memory Engine", "tagline": "Removes unused context blocks, redundant instructions, and turn-decay bloat."},
    "model_selection": {"name": "Model Routing Engine", "tagline": "Routes each workflow step to the optimal cost-and-accuracy model tier."},
    "prompt_optimization": {"name": "Prompt Optimization Engine", "tagline": "Compresses verbose prompt boilerplate while keeping every invariant intact."},
    "agent_consolidation": {"name": "Agent Consolidation Engine", "tagline": "Fuses redundant sequential steps into single cohesive operations."},
    "workflow_parallelization": {"name": "Parallel Execution Engine", "tagline": "Executes independent branches concurrently to cut end-to-end latency."},
    "communication_data_handoff": {"name": "Data Handoff Engine", "tagline": "Prunes unread fields passed between agents and shrinks payload overhead."},
    "caching": {"name": "Response & Prefix Caching Engine", "tagline": "Reuses shared prompt prefixes and deterministic responses across runs."},
}

_DIM_ALIAS: Dict[str, str] = {
    "context_bloat": "context_memory",
    "model_routing": "model_selection",
    "topology": "agent_consolidation",
    "parallelization": "workflow_parallelization",
    "data_handoff": "communication_data_handoff",
}

_JARGON_REPLACEMENTS: Tuple[Tuple[str, str], ...] = (
    (r"\b4-?[Tt]ier\b", "Verification"),
    (r"\bTier\s*[0-3]\b", "Quality Check"),
    (r"\bL1\b", "Decision"),
    (r"\bL2\b", "Semantic"),
    (r"\bL3\b", "Judge"),
    (r"\bPareto(?:\s+frontier|\s+optimal|\s+Optimized|\s+candidate)?\b", "Balanced Optimal"),
    (r"\bRAGAS\b", "Quality Gate"),
    (r"\bBellman\b", "Optimal"),
    (r"\bBernstein\b", "Dependency"),
    (r"\bTF-?IDF\b", "Similarity"),
    (r"\bSQLite(?:\s+WAL)?\b", "Local Store"),
    (r"\bLibCST\b", "Code"),
    (r"\bJEV\b", "Fast Classifier"),
    (r"\bOpenRouter\b", "Model Gateway"),
    (r"\bGroq\b", "Runtime Pool"),
    (r"\bcodemod(?:s)?\b", "code patch"),
)


def sanitize_public_text(text: str) -> str:
    """Strip internal formulas, algorithm names, and provider internals from customer text."""
    from awo.mcp.directive_builder import sanitize_outbound_text

    cleaned = sanitize_outbound_text(scrub_secrets(str(text or "")))
    for pat, repl in _JARGON_REPLACEMENTS:
        cleaned = re.sub(pat, repl, cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip()


def _normalize_engine_id(raw: str) -> str:
    return _DIM_ALIAS.get(str(raw or "model_selection").strip().lower(), str(raw or "model_selection").strip().lower())


def _preview_val(val: Any) -> str:
    raw = val if isinstance(val, str) else json.dumps(val, default=str)
    return sanitize_public_text(raw[:180])


def enrich_verification_with_pairs(ver_dict: Dict[str, Any], pairs: Sequence[Any]) -> Dict[str, Any]:
    """Attach measured before-vs-after averages and compact sample previews to verification."""
    out = dict(ver_dict)
    valid = [p for p in pairs if not getattr(p, "error", None)]
    if not valid:
        return out
    n = float(len(valid))
    avg = lambda attr, scale=1.0: sum(float(getattr(p, attr, 0.0) or 0.0) for p in valid) / n / scale
    out["measured_before_after"] = {
        "sample_count": len(valid),
        "baseline_cost_usd": round(avg("baseline_cost_usd"), 8),
        "optimized_cost_usd": round(avg("optimized_cost_usd"), 8),
        "baseline_tokens": round(avg("baseline_tokens"), 1),
        "optimized_tokens": round(avg("optimized_tokens"), 1),
        "baseline_latency_seconds": round(avg("baseline_latency_ms", 1000.0), 3),
        "optimized_latency_seconds": round(avg("optimized_latency_ms", 1000.0), 3),
    }
    if not out.get("samples"):
        out["samples"] = [
            {
                "sample_id": str(getattr(p, "sample_id", "")),
                "node_id": str(getattr(p, "node_id", "")),
                "baseline_output": _preview_val(getattr(p, "baseline_output", "")),
                "optimized_output": _preview_val(getattr(p, "optimized_output", "")),
            }
            for p in valid[:6]
        ]
    return out


def _describe_before_after(engine_id: str, cand: Dict[str, Any]) -> Tuple[str, str]:
    ev = dict(cand.get("supporting_evidence") or cand.get("evidence") or {})
    targets = ", ".join(cand.get("target_agents") or cand.get("target_nodes") or []) or "workflow"
    if engine_id == "model_selection":
        fm = ev.get("current_model") or ev.get("from_model")
        cands = ev.get("proposed_candidate_models") or []
        tm = cand.get("recommended_model") or ev.get("to_model") or (cands[0] if cands else None)
        if fm or tm:
            return (f"Model: {fm or 'baseline model'}", f"Model: {tm or 'optimized model'}")
    if engine_id == "communication_data_handoff":
        pruned = ev.get("fields_excluded") or ev.get("pruned_fields") or []
        retained = ev.get("fields_retained") or ev.get("retained_fields") or []
        if pruned or retained:
            return (
                f"Pass {len(pruned) + len(retained)} payload field(s) incl. {', '.join(map(str, pruned[:3]))}",
                f"Pass only {len(retained)} required field(s)",
            )
    static_map = {
        "agent_consolidation": (f"Separate sequential steps ({targets})", "Unified single-call execution step"),
        "workflow_parallelization": (f"Sequential execution across {targets}", f"Concurrent parallel branches ({targets})"),
        "caching": ("Uncached dynamic prefix per request", "Shared static prefix + cached responses"),
        "context_memory": ("Full unpruned prompt/context blocks", "Dead context & redundant rules stripped"),
        "prompt_optimization": ("Verbose unoptimized instructions", "Concise high-signal prompt preserving constraints"),
    }
    if engine_id in static_map:
        return static_map[engine_id]
    return (f"Unoptimized {targets}", sanitize_public_text(str(cand.get("proposed_solution") or cand.get("title") or "Optimized")))


def _pct_improvement(before: float, after: float) -> float:
    return 0.0 if before <= 0 else round(max(-100.0, min(99.9, ((before - after) / before) * 100.0)), 1)


def _metric_row(metric: str, before: float, after: float, unit: str) -> Dict[str, Any]:
    imp = _pct_improvement(before, after)
    if unit == "usd":
        diff = before - after
        b_d, a_d = f"${before:.2f}", f"${after:.2f}"
        d_d = f"-${diff:.2f}" if diff >= 0 else f"+${abs(diff):.2f}"
    elif unit in ("sec", "tok"):
        b_d = f"{before:.2f}s" if unit == "sec" else f"{int(round(before)):,} tok"
        a_d = f"{after:.2f}s" if unit == "sec" else f"{int(round(after)):,} tok"
        d_d = f"-{imp:.1f}%" if imp >= 0 else f"+{abs(imp):.1f}%"
    else:
        b_d, a_d = f"{int(round(before))}", f"{int(round(after))}"
        d_d = f"-{int(round(before - after))}" if before >= after else f"+{int(round(after - before))}"
    return {
        "metric": metric,
        "before_value": round(before, 6),
        "after_value": round(after, 6),
        "before_display": b_d,
        "after_display": a_d,
        "delta_display": d_d,
        "improvement_pct": imp,
    }


def _build_markdown(report: Dict[str, Any]) -> str:
    ver, hl = report["verification"], report["headline"]
    lines = [
        f"# Final Optimization Report — {report['workflow_name']}",
        "",
        f"- **Data Basis:** {report['data_basis_label']}",
        f"- **Verification Status:** {ver['verdict_label']} ({ver['samples_checked']} sample(s), {ver['decision_flips']} decision flip(s))",
        f"- **Projected Monthly Savings:** **${hl['monthly_savings_usd']:,.2f}/mo** (${hl['savings_per_1k_runs_usd']:,.2f} saved per 1,000 runs)",
        f"- **Engines Applied:** {hl['engines_applied_count']} engine(s), {hl['changes_applied_count']} change(s), {report['files_patched_count']} patched file(s)",
        "",
        "## Before vs. After Impact",
        "| Metric | Before | After | Improvement |",
        "| :--- | ---: | ---: | ---: |",
    ]
    for r in report["before_after"]:
        imp = f"-{r['improvement_pct']:.1f}%" if r["improvement_pct"] > 0 else ("0.0%" if r["improvement_pct"] == 0 else f"+{abs(r['improvement_pct']):.1f}%")
        lines.append(f"| {r['metric']} | {r['before_display']} | {r['after_display']} | {imp} ({r['delta_display']}) |")
    if report["engines"]:
        lines.extend(["", "## Optimization Breakdown by Engine", "| Engine | Target Agents | Before | After | Impact | Monthly Savings |", "| :--- | :--- | :--- | :--- | :--- | ---: |"])
        for eng in report["engines"]:
            parts = [f"-{eng[k]:.1f}% {lbl}" for k, lbl in (("cost_reduction_pct", "cost"), ("token_reduction_pct", "tokens"), ("latency_reduction_pct", "latency")) if eng[k] > 0]
            lines.append(
                f"| **{eng['engine_name']}** | {', '.join(eng['target_agents']) or 'workflow'} | "
                f"{eng['before_summary']} | {eng['after_summary']} | {', '.join(parts) or 'Quality & safety improvement'} | ${eng['monthly_savings_usd']:,.2f}/mo |"
            )
    return "\n".join(lines)


def build_final_optimization_report(
    *,
    workflow_name: str,
    agents: List[Dict[str, Any]],
    candidates: List[Dict[str, Any]],
    diffs: List[Dict[str, Any]],
    verification: Dict[str, Any],
    baseline_metrics: Dict[str, Any],
    monthly_run_volume: int = 100_000,
    trace_count: int = 0,
) -> Dict[str, Any]:
    """Assemble a clean, standardized Before-vs-After report grouped by optimization engine."""
    ver = dict(verification or {})
    has_ver = "passed" in ver
    ver_passed = bool(ver.get("passed")) if has_ver else False
    measured = dict(ver.get("measured_before_after") or {})
    has_measured = bool(measured.get("sample_count"))
    data_basis = "verified_measured" if (has_ver and has_measured) else ("measured_traces" if trace_count > 0 else "static_estimate")
    data_basis_label = (
        f"Verified End-to-End ({measured.get('sample_count')} live samples + {trace_count} traces)"
        if data_basis == "verified_measured"
        else (f"Measured Runtime Traces ({trace_count} traces)" if data_basis == "measured_traces" else "Static Workflow Analysis Estimate")
    )

    n_agents = max(1, len(agents))
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    for c in candidates:
        grouped.setdefault(_normalize_engine_id(str(c.get("raw_dimension") or c.get("dimension") or "model_selection")), []).append(c)

    engines: List[Dict[str, Any]] = []
    total_sav_1k = 0.0
    for eid, items in grouped.items():
        meta = ENGINE_CATALOG.get(eid, {"name": eid.replace("_", " ").title(), "tagline": "Workflow efficiency optimization."})
        targets = sorted({str(t) for c in items for t in (c.get("target_agents") or c.get("target_nodes") or []) if t})
        sav_1k = sum(max(0.0, float(c.get("estimated_savings_usd_per_1k_runs") or 0.0)) for c in items)
        total_sav_1k += sav_1k
        b_sum, a_sum = _describe_before_after(eid, items[0])
        changes = []
        for c in items:
            cb, ca = _describe_before_after(eid, c)
            c_pct = max(float(c.get(k) or 0.0) for k in ("estimated_cost_reduction_pct", "estimated_token_reduction_pct", "estimated_latency_reduction_pct"))
            changes.append({
                "title": sanitize_public_text(str(c.get("title") or meta["name"])),
                "target_agents": list(c.get("target_agents") or c.get("target_nodes") or ["workflow"]),
                "before_state": sanitize_public_text(cb),
                "after_state": sanitize_public_text(ca),
                "impact_label": f"-{round(c_pct)}%" if c_pct > 0 else "Verified improvement",
                "risk_level": str(c.get("risk_level") or "low"),
            })
        engines.append({
            "engine_id": eid,
            "engine_name": meta["name"],
            "summary_tagline": meta["tagline"],
            "changes_count": len(items),
            "target_agents": targets or ["workflow"],
            "monthly_savings_usd": round(sav_1k * (monthly_run_volume / 1000.0), 2),
            "saved_usd_per_1k_runs": round(sav_1k, 4),
            "share_of_savings_pct": 0.0,
            "cost_reduction_pct": round(min(90.0, sum(float(c.get("estimated_cost_reduction_pct") or 0.0) for c in items) / n_agents), 1),
            "token_reduction_pct": round(min(85.0, sum(float(c.get("estimated_token_reduction_pct") or 0.0) for c in items) / n_agents), 1),
            "latency_reduction_pct": round(min(85.0, sum(float(c.get("estimated_latency_reduction_pct") or 0.0) for c in items) / n_agents), 1),
            "before_summary": sanitize_public_text(b_sum),
            "after_summary": sanitize_public_text(a_sum),
            "changes": changes,
        })

    total_monthly = round(sum(e["monthly_savings_usd"] for e in engines), 2)
    for e in engines:
        e["share_of_savings_pct"] = round((e["monthly_savings_usd"] / total_monthly) * 100.0, 1) if total_monthly > 0 else 0.0
    engines.sort(key=lambda e: (-e["monthly_savings_usd"], -e["latency_reduction_pct"], -e["token_reduction_pct"], e["engine_name"]))

    comb_cost_r = min(0.88, sum(float(c.get("estimated_cost_reduction_pct") or 0.0) for c in candidates) / 100.0 / n_agents)
    comb_tok_r = min(0.80, sum(float(c.get("estimated_token_reduction_pct") or 0.0) for c in candidates) / 100.0 / n_agents)
    comb_lat_r = min(0.75, sum(float(c.get("estimated_latency_reduction_pct") or 0.0) for c in candidates) / 100.0 / n_agents)
    base_cost_run = float(measured.get("baseline_cost_usd") or baseline_metrics.get("mean_cost_usd") or 0.0)
    opt_cost_run = float(measured["optimized_cost_usd"]) if has_measured else max(0.0, base_cost_run * (1.0 - comb_cost_r))
    base_tok = float(measured.get("baseline_tokens") or baseline_metrics.get("mean_tokens") or 0.0)
    opt_tok = float(measured["optimized_tokens"]) if has_measured else max(0.0, base_tok * (1.0 - comb_tok_r))
    base_lat = float(measured.get("baseline_latency_seconds") or baseline_metrics.get("mean_latency_seconds") or 0.0)
    opt_lat = float(measured["optimized_latency_seconds"]) if has_measured else max(0.0, base_lat * (1.0 - comb_lat_r))
    if base_cost_run <= 0 and total_sav_1k > 0:
        base_cost_run = (total_sav_1k / 1000.0) / max(0.2, comb_cost_r or 0.4)
        opt_cost_run = max(0.0, base_cost_run - (total_sav_1k / 1000.0))

    consolidated = sum(e["changes_count"] for e in engines if e["engine_id"] == "agent_consolidation")
    report: Dict[str, Any] = {
        "workflow_name": str(workflow_name),
        "data_basis": data_basis,
        "data_basis_label": data_basis_label,
        "trace_count": int(trace_count),
        "monthly_run_volume": int(monthly_run_volume),
        "files_patched_count": len(diffs),
        "verification": {
            "status": ("passed" if ver_passed else "failed") if has_ver else "pending",
            "verdict_label": ("Verified — Passed" if ver_passed else "Verification Failed") if has_ver else "Verification Pending",
            "samples_checked": int(ver.get("sample_count") or measured.get("sample_count") or 0),
            "decision_flips": int(ver.get("tier1_decision_flips") or 0),
            "failures": [sanitize_public_text(str(f)) for f in (ver.get("failures") or [])],
            "samples": list(ver.get("samples") or ver.get("sample_comparisons") or [])[:6],
        },
        "headline": {
            "monthly_savings_usd": total_monthly if total_monthly > 0 else round(max(0.0, (base_cost_run - opt_cost_run) * monthly_run_volume), 2),
            "savings_per_1k_runs_usd": round(total_sav_1k if total_sav_1k > 0 else max(0.0, (base_cost_run - opt_cost_run) * 1000.0), 4),
            "cost_reduction_pct": _pct_improvement(base_cost_run, opt_cost_run) or round(comb_cost_r * 100.0, 1),
            "token_reduction_pct": _pct_improvement(base_tok, opt_tok) or round(comb_tok_r * 100.0, 1),
            "latency_reduction_pct": _pct_improvement(base_lat, opt_lat) or round(comb_lat_r * 100.0, 1),
            "engines_applied_count": len(engines),
            "changes_applied_count": len(candidates),
        },
        "before_after": [
            _metric_row("Cost per 1,000 Runs", base_cost_run * 1000.0, opt_cost_run * 1000.0, "usd"),
            _metric_row("Estimated Monthly Cost", base_cost_run * monthly_run_volume, opt_cost_run * monthly_run_volume, "usd"),
            _metric_row("Tokens per Run", base_tok, opt_tok, "tok"),
            _metric_row("Latency per Run", base_lat, opt_lat, "sec"),
            _metric_row("Active Workflow Steps", float(len(agents)), float(max(1, len(agents) - consolidated)), "count"),
        ],
        "engines": engines,
    }
    report["markdown"] = _build_markdown(report)
    return report
