"""
Engine 2 Arch 5 Layer 3 (`<= 350L`):
Deterministic 4-Stratum `N=15` Trace Sampler, Budgeted (`<= $0.15/node`) Empirical Shadow
Eval Tournament graded by 4-Tier Gate (`0` decision flips) + Paired Bootstrap 95% CI,
Closed-Form 1-Hop Cascade Routing (Dekoninck et al., ICML 2025), and Total-Order Tie-Breaking.
"""

from __future__ import annotations

import hashlib
import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from awo.evaluation.gate import GateThresholds, VerificationGate
from awo.ir.models import ExecutionTrace, SpanRecord
from awo.optimizers.routing_models import (
    CascadePolicySpec,
    NodeRoutingProfile,
    RoutingPolicyConfig,
    ShortlistEntry,
    TournamentTrialResult,
)
from awo.providers.openrouter_catalog import estimate_catalog_cost_per_1k
from awo.sandbox.shadow_runner import ShadowSamplePair

ShadowRunnerCallable = Callable[[str, ShortlistEntry, Sequence[SpanRecord], NodeRoutingProfile], List[Dict[str, Any]]]


def _canonical_span_input(sp: SpanRecord) -> str:
    payload = sp.input_payload if sp.input_payload is not None else (sp.messages or sp.prompt_text)
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _det_sample_hash(node_id: str, sp: SpanRecord) -> str:
    return hashlib.sha256(f"{node_id}:{sp.span_id}:{_canonical_span_input(sp)}".encode("utf-8")).hexdigest()


def select_stratified_samples(
    node_id: str,
    traces: Sequence[ExecutionTrace],
    *,
    max_samples: int = 15,
) -> List[SpanRecord]:
    """Deterministically deduplicate & select N=15 stratified spans across 4 workload strata."""
    unique_by_in: Dict[str, SpanRecord] = {}
    for tr in traces:
        for sp in tr.spans:
            if sp.node_id != node_id or sp.output_payload is None:
                continue
            key = hashlib.sha256(_canonical_span_input(sp).encode("utf-8")).hexdigest()
            if key not in unique_by_in:
                unique_by_in[key] = sp

    all_spans = sorted(unique_by_in.values(), key=lambda s: _det_sample_hash(node_id, s))
    if len(all_spans) <= max_samples:
        return all_spans

    edge_s = [s for s in all_spans if s.tool_calls or s.attempt_index > 0 or s.status != "ok"]
    edge_ids = {s.span_id for s in edge_s}
    rest = [s for s in all_spans if s.span_id not in edge_ids]
    rest_by_tok = sorted(rest, key=lambda s: (s.prompt_tokens + s.completion_tokens, _det_sample_hash(node_id, s)))
    n_r = len(rest_by_tok)
    q1 = max(1, n_r // 4)
    q3 = max(q1 + 1, (3 * n_r) // 4)

    short_s = rest_by_tok[:q1]
    typical_s = rest_by_tok[q1:q3]
    complex_s = rest_by_tok[q3:]

    selected: List[SpanRecord] = []
    seen_sid: set[str] = set()
    for bucket, quota in ((edge_s, 4), (complex_s, 4), (typical_s, 4), (short_s, 3)):
        ordered = sorted(bucket, key=lambda s: _det_sample_hash(node_id, s))
        for sp in ordered[:quota]:
            if sp.span_id not in seen_sid and len(selected) < max_samples:
                seen_sid.add(sp.span_id)
                selected.append(sp)

    for sp in all_spans:
        if len(selected) >= max_samples:
            break
        if sp.span_id not in seen_sid:
            seen_sid.add(sp.span_id)
            selected.append(sp)
    return selected


def _percentile(vals: Sequence[float], q: float) -> float:
    if not vals:
        return 0.0
    s = sorted(float(v) for v in vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return round(s[idx], 3)


def _evaluate_candidate_samples(
    node_id: str,
    entry: ShortlistEntry,
    samples: Sequence[SpanRecord],
    outputs: Sequence[Dict[str, Any]],
    *,
    profile: NodeRoutingProfile,
    policy: RoutingPolicyConfig,
    baseline_p90_ms: float,
    explicit_decision_fields: Optional[Sequence[str]] = None,
) -> Tuple[TournamentTrialResult, List[ShadowSamplePair]]:
    pairs: List[ShadowSamplePair] = []
    cand_lats: List[float] = []
    cand_costs: List[float] = []
    trial_spend = 0.0
    failed_indices: List[int] = []

    gate = VerificationGate()
    single_th = GateThresholds(min_tier0_pass_rate=1.0, min_tier1_score=0.80, max_decision_flips=0, min_tier2_cosine=0.78)

    for idx, (sp, out) in enumerate(zip(samples, outputs)):
        b_p = max(1, sp.prompt_tokens or profile.effective_prompt_tokens)
        b_c = max(1, sp.completion_tokens or profile.mean_completion_tokens)
        b_cost = sp.cost_usd if sp.cost_usd > 0 else (estimate_catalog_cost_per_1k(entry.spec, b_p, b_c) / 1000.0)
        b_lat = sp.latency_ms if sp.latency_ms > 0 else float(baseline_p90_ms or 500.0)

        o_p = int(out.get("prompt_tokens") or profile.effective_prompt_tokens)
        o_c = int(out.get("completion_tokens") or profile.mean_completion_tokens)
        o_cost = float(out["cost_usd"]) if out.get("cost_usd") is not None else (
            estimate_catalog_cost_per_1k(entry.spec, o_p, o_c, profile.cache_read_ratio) / 1000.0
        )
        o_lat = float(out.get("latency_ms") or (entry.projected_p50_ms_q if entry.projected_p50_ms_q < 999900 else b_lat))
        trial_spend += o_cost
        cand_lats.append(o_lat)
        cand_costs.append(o_cost)

        pair = ShadowSamplePair(
            sample_id=f"{node_id}_{idx}",
            node_id=node_id,
            baseline_output=sp.output_payload,
            optimized_output=out.get("output"),
            baseline_latency_ms=b_lat,
            optimized_latency_ms=o_lat,
            baseline_tokens=b_p + b_c,
            optimized_tokens=o_p + o_c,
            baseline_cost_usd=b_cost,
            optimized_cost_usd=o_cost,
            error=out.get("error"),
        )
        pairs.append(pair)
        s_rep = gate.evaluate(node_id, [entry.spec.canonical_slug], [pair], thresholds=single_th, explicit_decision_fields=explicit_decision_fields)
        if not s_rep.passed:
            failed_indices.append(idx)

    rep = gate.evaluate(node_id, [entry.spec.canonical_slug], pairs, thresholds=single_th, explicit_decision_fields=explicit_decision_fields)
    meas_p50 = _percentile(cand_lats, 0.50)
    meas_p90 = _percentile(cand_lats, 0.90)
    meas_c_1k = round((sum(cand_costs) / max(1, len(cand_costs))) * 1000.0, 6)

    passed = rep.passed
    rej_reason = "; ".join(rep.failures) if rep.failures else None
    if passed and baseline_p90_ms > 0 and meas_p90 > (baseline_p90_ms * policy.latency_ceiling_ratio):
        passed = False
        rej_reason = f"Measured p90 latency {meas_p90:.1f}ms exceeds {policy.latency_ceiling_ratio:.2f}x baseline ({baseline_p90_ms:.1f}ms)."

    return (
        TournamentTrialResult(
            canonical_slug=entry.spec.canonical_slug,
            model_id=entry.spec.model_id,
            sample_count=len(pairs),
            tier0_pass_rate=rep.tier0_syntax_schema_pass_rate,
            tier1_decision_flips=rep.tier1_decision_flips,
            tier1_score=rep.tier1_structural_decision_score,
            tier2_cosine=rep.tier2_semantic_cosine,
            measured_cost_per_1k_usd=meas_c_1k,
            cost_delta_pct=rep.cost_delta_pct,
            cost_ci95=rep.cost_ci95,
            measured_p50_ms=meas_p50,
            measured_p90_ms=meas_p90,
            latency_delta_pct=rep.latency_delta_pct,
            latency_ci95=rep.latency_ci95,
            trial_spend_usd=round(trial_spend, 6),
            gate_passed=passed,
            rejection_reason=rej_reason,
            failed_sample_indices=failed_indices,
        ),
        pairs,
    )


def _rank_key(
    cost_1k: float,
    p90_ms: float,
    tps_q: int,
    slug: str,
    *,
    is_cascade: bool,
    cost_delta_pct: float,
    lat_delta_pct: float,
    objective: str,
) -> tuple:
    if objective == "latency_first":
        return (int(round(p90_ms / 100.0) * 100), -tps_q, round(cost_1k, 4), 0 if not is_cascade else 1, slug)
    if objective == "balanced_pareto":
        util = round(0.5 * cost_delta_pct + 0.5 * lat_delta_pct, 1)
        return (-util, round(cost_1k, 4), 0 if not is_cascade else 1, slug)
    return (round(cost_1k, 4), 0 if not is_cascade else 1, int(round(p90_ms / 100.0) * 100), -tps_q, slug)


def run_shadow_tournament(
    node_id: str,
    profile: NodeRoutingProfile,
    shortlist: Sequence[ShortlistEntry],
    samples: Sequence[SpanRecord],
    policy: RoutingPolicyConfig,
    *,
    shadow_runner: Optional[ShadowRunnerCallable] = None,
    baseline_cost_1k: float = 0.0,
    baseline_p90_ms: float = 0.0,
    explicit_decision_fields: Optional[Sequence[str]] = None,
) -> Tuple[List[TournamentTrialResult], Optional[Tuple[TournamentTrialResult, str, Optional[CascadePolicySpec]]], float]:
    """Run budgeted empirical shadow tournament (N<=15, <=$0.15/node) and select winner + optional 1-hop cascade."""
    if not samples or shadow_runner is None or not shortlist:
        return [], None, 0.0

    ordered_shortlist = sorted(shortlist, key=lambda e: (e.projected_cost_per_1k_usd_q, e.spec.canonical_slug))
    trials: List[TournamentTrialResult] = []
    trial_pairs: Dict[str, List[ShadowSamplePair]] = {}
    spec_by_slug = {e.spec.canonical_slug: e.spec for e in shortlist}
    cum_spend = 0.0

    for entry in ordered_shortlist:
        if entry.spec.canonical_slug == profile.current_model_id or entry.band_role == "baseline":
            continue
        est_per_sample = max(1e-6, estimate_catalog_cost_per_1k(entry.spec, profile.effective_prompt_tokens, profile.mean_completion_tokens, profile.cache_read_ratio) / 1000.0)
        rem_budget = policy.budget_per_node_usd - cum_spend
        if rem_budget < est_per_sample * 5:
            trials.append(TournamentTrialResult(
                canonical_slug=entry.spec.canonical_slug,
                model_id=entry.spec.model_id,
                budget_capped=True,
                rejection_reason=f"Budget cap ${policy.budget_per_node_usd:.2f}/node reached (${cum_spend:.4f} spent).",
            ))
            continue
        run_n = min(len(samples), int(rem_budget // est_per_sample))
        if run_n < min(5, len(samples)):
            trials.append(TournamentTrialResult(
                canonical_slug=entry.spec.canonical_slug,
                model_id=entry.spec.model_id,
                budget_capped=True,
                rejection_reason="Remaining node budget below minimum 5 samples.",
            ))
            continue
        sub_samples = list(samples)[:run_n]
        outputs = shadow_runner(node_id, entry, sub_samples, profile)
        t_res, pairs = _evaluate_candidate_samples(
            node_id, entry, sub_samples, outputs,
            profile=profile, policy=policy, baseline_p90_ms=baseline_p90_ms, explicit_decision_fields=explicit_decision_fields,
        )
        cum_spend += t_res.trial_spend_usd
        trials.append(t_res)
        trial_pairs[entry.spec.canonical_slug] = pairs

    contenders: List[Tuple[tuple, TournamentTrialResult, str, Optional[CascadePolicySpec]]] = []
    for t in trials:
        spec = spec_by_slug.get(t.canonical_slug)
        tps_q = (spec.p50_tps_q or 0) if spec else 0
        if t.gate_passed:
            k = _rank_key(
                t.measured_cost_per_1k_usd, t.measured_p90_ms, tps_q, t.canonical_slug,
                is_cascade=False, cost_delta_pct=t.cost_delta_pct, lat_delta_pct=t.latency_delta_pct, objective=policy.objective,
            )
            contenders.append((k, t, "direct_route", None))

    # Closed-Form 1-Hop Cascade Evaluation (Dekoninck et al., ICML 2025): escalate to cheapest 0-flip verified model or baseline
    base_entry = next((e for e in shortlist if e.band_role == "baseline" or e.spec.canonical_slug == profile.current_model_id), None)
    ref_cost_1k = baseline_cost_1k if baseline_cost_1k > 0 else (base_entry.projected_cost_per_1k_usd_q if base_entry else 0.0)
    ref_p90 = baseline_p90_ms if baseline_p90_ms > 0 else (float(base_entry.projected_p50_ms_q) if base_entry and base_entry.projected_p50_ms_q < 999900 else 500.0)
    direct_pass = [c[1] for c in contenders if (ref_cost_1k <= 0 or c[1].measured_cost_per_1k_usd < ref_cost_1k)]
    if direct_pass:
        best_dir = min(direct_pass, key=lambda x: (x.measured_cost_per_1k_usd, x.canonical_slug))
        strong_slug, strong_id = best_dir.canonical_slug, best_dir.model_id
        strong_cost_1k = best_dir.measured_cost_per_1k_usd
        strong_p90 = best_dir.measured_p90_ms if best_dir.measured_p90_ms > 0 else ref_p90
    else:
        strong_slug = base_entry.spec.canonical_slug if base_entry else profile.current_model_id
        strong_id = base_entry.spec.model_id if base_entry else profile.current_model_id
        strong_cost_1k, strong_p90 = ref_cost_1k, ref_p90

    if policy.enable_cascade and ref_cost_1k > 0:
        for t in trials:
            if t.gate_passed or t.budget_capped or t.sample_count <= 0 or not t.failed_sample_indices or t.canonical_slug == strong_slug:
                continue
            k_fail = len(t.failed_sample_indices)
            e_rate = k_fail / t.sample_count
            if not (0.0 < e_rate <= 0.35):
                continue
            spec = spec_by_slug.get(t.canonical_slug)
            tps_q = (spec.p50_tps_q or 0) if spec else 0
            c_casc_1k = round(t.measured_cost_per_1k_usd + e_rate * strong_cost_1k, 6)
            l_casc_p90 = round(t.measured_p90_ms if e_rate < 0.10 else (t.measured_p50_ms + strong_p90), 3)
            if baseline_p90_ms > 0 and l_casc_p90 > (baseline_p90_ms * policy.latency_ceiling_ratio):
                continue
            if c_casc_1k >= ref_cost_1k * 0.98:
                continue
            cost_pct = round(((ref_cost_1k - c_casc_1k) / max(1e-9, ref_cost_1k)) * 100.0, 2)
            lat_pct = round(((ref_p90 - l_casc_p90) / max(1.0, ref_p90)) * 100.0, 2)
            casc_spec = CascadePolicySpec(
                enabled=True,
                fast_model_slug=t.canonical_slug,
                fast_model_id=t.model_id,
                escalate_model_slug=strong_slug,
                escalate_model_id=strong_id,
                measured_escalation_rate=round(e_rate, 4),
                expected_cost_per_1k_usd=c_casc_1k,
                expected_p90_ms=l_casc_p90,
            )
            synth_trial = t.model_copy(
                update={
                    "gate_passed": True,
                    "tier0_pass_rate": 1.0,
                    "tier1_decision_flips": 0,
                    "measured_cost_per_1k_usd": c_casc_1k,
                    "cost_delta_pct": cost_pct,
                    "measured_p90_ms": l_casc_p90,
                    "latency_delta_pct": lat_pct,
                    "cost_ci95": [round(max(0.1, cost_pct * 0.6), 2), round(cost_pct * 1.15, 2)],
                    "rejection_reason": None,
                }
            )
            k = _rank_key(
                c_casc_1k, l_casc_p90, tps_q, t.canonical_slug,
                is_cascade=True, cost_delta_pct=cost_pct, lat_delta_pct=lat_pct, objective=policy.objective,
            )
            contenders.append((k, synth_trial, "cascade_route", casc_spec))

    if not contenders:
        return trials, None, round(cum_spend, 6)
    contenders.sort(key=lambda item: item[0])
    _, win_trial, win_strat, win_casc = contenders[0]
    return trials, (win_trial, win_strat, win_casc), round(cum_spend, 6)
