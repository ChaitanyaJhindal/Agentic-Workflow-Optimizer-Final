"""
4-Tier Statistical Behavioral Equivalence & Quality Gate:
  - Tier 0: Hard Invariants (syntax valid, zero runtime errors, valid JSON when expected)
  - Tier 1: ID-safe Canonical Structural & Decision Match (0 decision flips allowed)
  - Tier 2: Semantic Cosine Similarity (TF-IDF)
  - Tier 3: Optional Swap-Consistent Pairwise LLM Judge (eliminating A/B position bias)
  - Statistical Rigor: Paired Bootstrap 95% CI on Latency & Cost savings + Pareto Frontier selection.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass
import json
from typing import Any, Callable, Dict, Iterable, List, Optional

from awo.config import run_coro_safely
from awo.evaluation.equivalence import (
    _try_parse_json,
    clopper_pearson_ci,
    clopper_pearson_upper_error,
    compute_tier1_equivalence,
    compute_tier2_cosine,
    evaluate_swap_consistent_pair,
    paired_bootstrap_ci,
)
from awo.indexing.budget_packer import minified_json, pack_json_diff
from awo.ir.models import VerificationReport
from awo.providers.base import BaseLLMProvider, LLMRequest
from awo.sandbox.shadow_runner import ShadowSamplePair

__all__ = [
    "GateThresholds",
    "VerificationGate",
    "build_openrouter_judge_callable",
    "clopper_pearson_ci",
    "clopper_pearson_upper_error",
    "compute_tier1_equivalence",
    "compute_tier2_cosine",
    "evaluate_swap_consistent_pair",
    "paired_bootstrap_ci",
    "select_pareto_verified_configs",
]


@dataclass
class GateThresholds:
    min_tier0_pass_rate: float = 1.0
    min_tier1_score: float = 0.80
    max_decision_flips: int = 0
    min_tier2_cosine: float = 0.75
    min_tier3_judge_score: Optional[float] = 0.75
    min_tier0_ci95_low: Optional[float] = None
    max_flip_rate_ci95_high: Optional[float] = None


class VerificationGate:
    """Evaluates shadow replay or offline pairs across Tiers 0..3 with paired bootstrap CIs."""

    def evaluate(
        self,
        workflow_id: str,
        candidate_ids: List[str],
        pairs: List[ShadowSamplePair],
        *,
        thresholds: Optional[GateThresholds] = None,
        explicit_decision_fields: Optional[Iterable[str]] = None,
        judge_callable: Optional[Callable[[Any, Any], Dict[str, Any]]] = None,
        grey_zone_only: bool = False,
        emit_admin_trace: bool = True,
    ) -> VerificationReport:
        import time
        from awo.tracing import TraceKey, record_trace

        t0 = time.perf_counter()
        report = self._evaluate_impl(
            workflow_id,
            candidate_ids,
            pairs,
            thresholds=thresholds,
            explicit_decision_fields=explicit_decision_fields,
            judge_callable=judge_callable,
            grey_zone_only=grey_zone_only,
        )
        if emit_admin_trace:
            record_trace(
                trace_key=TraceKey.GATE_VERIFY_PASS if report.passed else TraceKey.GATE_VERIFY_FAIL,
                workflow_name=workflow_id,
                status="ok" if report.passed else "fail",
                title=f"Gate {'PASS' if report.passed else 'FAIL'} ({workflow_id})",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                input_data={"candidate_ids": list(candidate_ids), "sample_count": len(pairs)},
                output_data={
                    "passed": report.passed,
                    "decision_flips": report.tier1_decision_flips,
                    "failures": list(report.failures or [])[:5],
                },
            )
        return report

    def _evaluate_impl(
        self,
        workflow_id: str,
        candidate_ids: List[str],
        pairs: List[ShadowSamplePair],
        *,
        thresholds: Optional[GateThresholds] = None,
        explicit_decision_fields: Optional[Iterable[str]] = None,
        judge_callable: Optional[Callable[[Any, Any], Dict[str, Any]]] = None,
        grey_zone_only: bool = False,
    ) -> VerificationReport:
        th = thresholds or GateThresholds()
        if not pairs:
            return VerificationReport(
                workflow_id=workflow_id,
                candidate_ids=candidate_ids,
                passed=False,
                failures=["No evaluation samples provided."],
            )

        tier0_ok = 0
        l1_scores: List[float] = []
        l2_scores: List[float] = []
        l3_scores: List[float] = []
        flips = 0
        flip_samples = 0
        failures: List[str] = []

        for p in pairs:
            if p.error or p.optimized_output is None:
                continue
            # Tier 0: if baseline was JSON dict/list, optimized must parse cleanly as JSON too
            b_parsed = _try_parse_json(p.baseline_output)
            o_parsed = _try_parse_json(p.optimized_output)
            if isinstance(b_parsed, (dict, list)) and not isinstance(o_parsed, (dict, list)):
                continue
            tier0_ok += 1

            t1 = compute_tier1_equivalence(
                p.baseline_output,
                p.optimized_output,
                explicit_decision_fields=explicit_decision_fields,
            )
            l1_scores.append(t1["score"])
            f_i = int(t1["decision_flips"])
            flips += f_i
            if f_i > 0:
                flip_samples += 1
            l2_cos = compute_tier2_cosine(p.baseline_output, p.optimized_output)
            l2_scores.append(l2_cos)

            if judge_callable is not None:
                skip_grey = (
                    grey_zone_only
                    and (t1["decision_flips"] > 0 or (t1["score"] >= 0.98 and l2_cos >= 0.92))
                )
                if not skip_grey:
                    sw = evaluate_swap_consistent_pair(p.baseline_output, p.optimized_output, judge_callable)
                    l3_scores.append(sw["score"])
                    if not sw["swap_consistent"]:
                        failures.append(f"Sample '{p.sample_id}' failed Tier 3 judge swap-consistency check.")

        t0_rate = round(tier0_ok / len(pairs), 4)
        t0_ci_low, _ = clopper_pearson_ci(tier0_ok, len(pairs))
        flip_ci_high = clopper_pearson_upper_error(flip_samples, len(pairs))
        mean_l1 = round(statistics.mean(l1_scores), 4) if l1_scores else 0.0
        mean_l2 = round(statistics.mean(l2_scores), 4) if l2_scores else 0.0
        mean_l3 = round(statistics.mean(l3_scores), 4) if l3_scores else None

        c_ids = [str(p.cluster_id or p.sample_id) for p in pairs]
        distinct_c = len(set(c_ids))
        use_clusters = any(p.cluster_id for p in pairs) and (2 <= distinct_c < len(pairs))
        cl_arg = c_ids if use_clusters else None

        lat_delta, lat_ci = paired_bootstrap_ci(
            [p.baseline_latency_ms for p in pairs],
            [p.optimized_latency_ms for p in pairs],
            cluster_ids=cl_arg,
        )
        cost_delta, cost_ci = paired_bootstrap_ci(
            [p.baseline_cost_usd for p in pairs],
            [p.optimized_cost_usd for p in pairs],
            cluster_ids=cl_arg,
        )
        tok_delta, _ = paired_bootstrap_ci(
            [float(p.baseline_tokens) for p in pairs],
            [float(p.optimized_tokens) for p in pairs],
            cluster_ids=cl_arg,
        )

        if t0_rate < th.min_tier0_pass_rate:
            failures.append(f"Tier 0 pass rate {t0_rate:.2f} < {th.min_tier0_pass_rate:.2f}")
        if th.min_tier0_ci95_low is not None and t0_ci_low < th.min_tier0_ci95_low:
            failures.append(f"Tier 0 Clopper-Pearson CI95 low {t0_ci_low:.4f} < {th.min_tier0_ci95_low:.4f}")
        if mean_l1 < th.min_tier1_score:
            failures.append(f"Tier 1 structural score {mean_l1:.2f} < {th.min_tier1_score:.2f}")
        if flips > th.max_decision_flips:
            failures.append(f"Tier 1 decision flips {flips} > {th.max_decision_flips}")
        if th.max_flip_rate_ci95_high is not None and flip_ci_high > th.max_flip_rate_ci95_high:
            failures.append(f"Flip-rate Clopper-Pearson upper {flip_ci_high:.4f} > {th.max_flip_rate_ci95_high:.4f}")
        if mean_l2 < th.min_tier2_cosine:
            failures.append(f"Tier 2 semantic cosine {mean_l2:.2f} < {th.min_tier2_cosine:.2f}")
        if mean_l3 is not None and th.min_tier3_judge_score is not None and mean_l3 < th.min_tier3_judge_score:
            failures.append(f"Tier 3 swap-judge score {mean_l3:.2f} < {th.min_tier3_judge_score:.2f}")

        passed = len(failures) == 0
        return VerificationReport(
            workflow_id=workflow_id,
            candidate_ids=candidate_ids,
            passed=passed,
            sample_count=len(pairs),
            tier0_syntax_schema_pass_rate=t0_rate,
            tier1_structural_decision_score=mean_l1,
            tier1_decision_flips=flips,
            tier2_semantic_cosine=mean_l2,
            tier3_swap_judge_score=mean_l3,
            latency_delta_pct=lat_delta,
            latency_ci95=lat_ci,
            cost_delta_pct=cost_delta,
            cost_ci95=cost_ci,
            token_delta_pct=tok_delta,
            tier0_pass_ci95_low=t0_ci_low,
            decision_flip_rate_ci95_high=flip_ci_high,
            clustered_bootstrap_used=use_clusters,
            cluster_count=distinct_c,
            pareto_optimal=passed,
            failures=failures,
        )


def select_pareto_verified_configs(reports: List[VerificationReport]) -> List[VerificationReport]:
    """Return non-dominated `passed=True` configurations maximizing cost_delta_pct & latency_delta_pct."""
    eligible = [r for r in reports if r.passed]
    frontier: List[VerificationReport] = []
    for a in eligible:
        dominated = False
        for b in eligible:
            if a is b:
                continue
            no_worse = (
                b.cost_delta_pct >= a.cost_delta_pct
                and b.latency_delta_pct >= a.latency_delta_pct
                and b.tier1_structural_decision_score >= a.tier1_structural_decision_score
            )
            strictly_better = (
                b.cost_delta_pct > a.cost_delta_pct
                or b.latency_delta_pct > a.latency_delta_pct
                or b.tier1_structural_decision_score > a.tier1_structural_decision_score
            )
            if no_worse and strictly_better:
                dominated = True
                break
        if not dominated:
            a.pareto_optimal = True
            frontier.append(a)
        else:
            a.pareto_optimal = False
    return frontier


def build_openrouter_judge_callable(
    provider: BaseLLMProvider,
    *,
    model: Optional[str] = None,
    max_diff_chars: int = 2400,
) -> Callable[[Any, Any], Dict[str, Any]]:
    """
    Create a token-minimal Tier-3 pairwise judge using diff-only JSON packing and
    OpenRouter fast tier (tries JEV fast-pass when available on `OpenRouterProvider`).
    """

    def _judge(a: Any, b: Any) -> Dict[str, Any]:
        diff_pkt = pack_json_diff(a, b, max_chars=max_diff_chars)

        async def _invoke() -> Dict[str, Any]:
            if hasattr(provider, "call_jev"):
                try:
                    jev_res = await provider.call_jev(
                        {"diff_packet": diff_pkt},
                        {
                            "is_equivalent": {
                                "type": "noul",
                                "instructions": "Verify whether output B preserves all decisions and core facts of output A.",
                            }
                        },
                    )
                    ans = (jev_res.get("answers") or {}).get("is_equivalent") or {}
                    prob = float((ans.get("probabilities") or {}).get("true", ans.get("confidence", 0.0)))
                    if prob >= 0.85 or prob <= 0.15:
                        return {"equivalent": prob >= 0.85, "winner": "tie" if prob >= 0.85 else "A", "score": prob}
                except Exception:
                    pass

            req = LLMRequest(
                messages=[
                    {
                        "role": "system",
                        "content": 'Judge equivalence from diff ONLY. Return JSON: {"equivalent":bool,"winner":"A"|"B"|"tie","score":float}.',
                    },
                    {"role": "user", "content": minified_json(diff_pkt)},
                ],
                model=model or getattr(getattr(provider, "settings", None), "openrouter_fast_model", None),
                temperature=0.0,
                max_tokens=160,
                response_format={"type": "json_object"},
            )
            resp = await provider.complete(req)
            parsed = json.loads(resp.content.strip())
            return {
                "equivalent": bool(parsed.get("equivalent", False)),
                "winner": str(parsed.get("winner", "tie")),
                "score": float(parsed.get("score", 0.0)),
            }

        return run_coro_safely(_invoke())

    return _judge
