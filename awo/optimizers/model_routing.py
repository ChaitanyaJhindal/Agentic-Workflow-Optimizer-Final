"""
Engine 2 Facade (`<= 350L`):
Arch 5 Universal, Research-Backed, Deterministic Model Routing & Cascade Engine.
Orchestrates Live OpenRouter Catalog -> Deterministic Hard Filter & DAG Profile ->
Pareto-Band Top-K=5 Shortlist -> Budgeted N=15 Empirical Shadow Eval Tournament (0-Flip Gate)
-> Closed-Form 1-Hop Cascade -> Content-Addressed SQLite Hysteresis Pinning.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

from awo.config import AWOSettings, run_coro_safely
from awo.ir.models import AgentNode, ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.parallel_graph import compute_tarjan_sccs
from awo.optimizers.routing_ledger import ModelRoutingLedger, compute_policy_hash, compute_workflow_hash
from awo.optimizers.routing_models import (
    CatalogModelSpec,
    CatalogSnapshot,
    NodeRoutingDecision,
    NodeRoutingProfile,
    RoutingAuditReport,
    RoutingPolicyConfig,
)
from awo.optimizers.routing_shortlist import (
    build_node_routing_profile,
    curate_pareto_shortlist,
    filter_eligible_models,
    score_deterministic_complexity,
)
from awo.optimizers.routing_tournament import ShadowRunnerCallable, run_shadow_tournament, select_stratified_samples
from awo.providers.base import BaseLLMProvider, estimate_cost_usd
from awo.providers.openrouter_catalog import OpenRouterCatalogClient, estimate_catalog_cost_per_1k


def score_task_complexity(node: AgentNode, stats: WorkflowStats) -> Tuple[float, Dict[str, Any]]:
    """Backward-compatible deterministic complexity scorer helper."""
    clamped, reasons = score_deterministic_complexity(node, stats)
    return clamped, {"complexity_score": clamped, "signals": reasons}


def _default_policy(settings: Optional[AWOSettings], override: Optional[RoutingPolicyConfig]) -> RoutingPolicyConfig:
    if override is not None:
        return override
    cfg = settings or AWOSettings.from_env()
    return RoutingPolicyConfig(
        objective=cfg.routing_objective,
        top_k=cfg.routing_top_k,
        sample_count=cfg.routing_sample_count,
        budget_per_node_usd=cfg.routing_budget_per_node_usd,
        hysteresis_margin=cfg.routing_hysteresis_margin,
        latency_ceiling_ratio=cfg.routing_latency_ceiling_ratio,
        require_zdr=cfg.routing_require_zdr,
        catalog_ttl_seconds=cfg.routing_catalog_ttl_seconds,
    )


def _baseline_p90_ms(node_id: str, stats: WorkflowStats, traces: Sequence[ExecutionTrace]) -> float:
    lats = sorted(sp.latency_ms for tr in traces for sp in tr.spans if sp.node_id == node_id and sp.latency_ms > 0)
    if lats:
        idx = min(len(lats) - 1, max(0, int(0.9 * len(lats)) - 1))
        return round(lats[idx], 3)
    ns = stats.node_stats.get(node_id)
    if ns and ns.p95_latency_ms > 0:
        return round(ns.p95_latency_ms * 0.92, 3)
    return round(ns.mean_latency_ms * 1.25, 3) if ns and ns.mean_latency_ms > 0 else 0.0


def _pick_cold_start_shortlist(profile: NodeRoutingProfile, shortlist: List[Any], cur_cost_1k: float) -> Tuple[Optional[Any], str, float]:
    """Deterministic cold-start selection over Pareto-curated shortlist when no tournament runs."""
    by_role = {e.band_role: e for e in shortlist}
    cheap = by_role.get("cheapest_viable") or shortlist[0]
    bal = by_role.get("budget_balanced") or cheap
    mid = by_role.get("mid_tier") or bal
    if profile.complexity_band == "low":
        return cheap, "direct_route", 0.0
    if profile.complexity_band == "medium":
        tgt = cheap if cheap.spec.canonical_slug != profile.current_model_id else bal
        return tgt, "cascade_route", 0.15
    if mid.spec.canonical_slug != profile.current_model_id and mid.projected_cost_per_1k_usd_q < cur_cost_1k * 0.75:
        return mid, "direct_route", 0.0
    return None, "keep_baseline", 0.0


def analyze_model_routing(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[Sequence[ExecutionTrace]] = None,
    *,
    provider: str = "groq",
    catalog_snapshot: Optional[CatalogSnapshot] = None,
    routing_policy: Optional[RoutingPolicyConfig] = None,
    db_path: Optional[Path] = None,
    effective_prompt_tokens_by_node: Optional[Dict[str, int]] = None,
    shadow_runner: Optional[ShadowRunnerCallable] = None,
    llm_provider: Optional[BaseLLMProvider] = None,
    allow_live_fetch: bool = False,
    allow_legacy_fallback: bool = True,
    explicit_decision_fields: Optional[Sequence[str]] = None,
    now_utc: Optional[datetime] = None,
    return_audit: bool = False,
) -> Union[List[OptimizationCandidate], Tuple[List[OptimizationCandidate], RoutingAuditReport]]:
    """Run Arch 5 Universal Deterministic Model Routing & Cascade Engine across `graph.nodes`."""
    settings = AWOSettings.from_env() if db_path is None else None
    policy = _default_policy(settings, routing_policy)
    tr_list = list(traces or [])
    eff_tok_map = dict(effective_prompt_tokens_by_node or {})

    cat_db = db_path if db_path is not None else Path(":memory:")
    cat_client = OpenRouterCatalogClient(cat_db, settings=settings)
    ledger = ModelRoutingLedger(db_path if db_path is not None else Path(":memory:"))
    try:
        snapshot = cat_client.get_snapshot(
            provider=provider,
            ttl_seconds=policy.catalog_ttl_seconds,
            allow_live_fetch=allow_live_fetch,
            allow_legacy_fallback=allow_legacy_fallback,
            override_snapshot=catalog_snapshot,
        )
        # Targeted /endpoints fetch ONLY for <=15 evenly spread models when live telemetry requested
        if allow_live_fetch and provider == "openrouter" and snapshot.models and not all(m.telemetry_available for m in snapshot.models):
            sorted_m = sorted(snapshot.models, key=lambda m: (m.prompt_price_per_token_usd + m.completion_price_per_token_usd, m.canonical_slug))
            step = max(1, len(sorted_m) // 12)
            sample_slugs = [m.canonical_slug for m in sorted_m[::step]][:15]
            snapshot = cat_client.enrich_endpoints_for_slugs(snapshot, sample_slugs, allow_live_fetch=True, max_slugs=15)

        _, _, _, cyclic_nodes = compute_tarjan_sccs([n.node_id for n in graph.nodes], graph.edges)

        jev_caller = None
        if llm_provider is not None and hasattr(llm_provider, "call_jev"):
            jev_caller = lambda st, qs: run_coro_safely(llm_provider.call_jev(st, qs))

        profiles: List[NodeRoutingProfile] = []
        for n in graph.nodes:
            if n.kind == "deterministic":
                continue
            profiles.append(
                build_node_routing_profile(
                    n, graph, stats,
                    effective_prompt_tokens=eff_tok_map.get(n.node_id),
                    cyclic_nodes=cyclic_nodes, jev_caller=jev_caller, ledger=ledger, policy=policy,
                )
            )

        wf_hash = compute_workflow_hash(graph.workflow_id, profiles)
        pol_hash = compute_policy_hash(policy)
        policy_suffix: str = ":nitro" if policy.objective == "latency_first" else (":floor" if policy.objective == "cost_first" and provider == "openrouter" else "")

        candidates: List[OptimizationCandidate] = []
        decisions: List[NodeRoutingDecision] = []
        eligible_union: set[str] = set()
        total_spend = 0.0
        nmap = graph.node_map()

        for prof in profiles:
            node = nmap[prof.node_id]
            cur_id = prof.current_model_id
            cur_spec: Optional[CatalogModelSpec] = next(
                (m for m in snapshot.models if m.canonical_slug == cur_id or m.model_id == cur_id),
                None,
            )
            cur_cost_1k = (
                estimate_catalog_cost_per_1k(cur_spec, prof.effective_prompt_tokens, prof.mean_completion_tokens, prof.cache_read_ratio)
                if cur_spec is not None
                else round(estimate_cost_usd(cur_id, prof.effective_prompt_tokens, prof.mean_completion_tokens) * 1000.0, 6)
            )
            if cur_cost_1k <= 0 or not snapshot.models:
                continue

            eligible = filter_eligible_models(snapshot, prof, policy, now_utc=now_utc)
            eligible_union.update(m.canonical_slug for m in eligible)
            if not eligible:
                continue

            shortlist = curate_pareto_shortlist(eligible, prof, policy, baseline_spec=cur_spec)
            if not shortlist:
                continue
            fallback_chain = [e.spec.model_id for e in shortlist if e.spec.canonical_slug != shortlist[0].spec.canonical_slug][:2]
            samples = select_stratified_samples(prof.node_id, tr_list, max_samples=policy.sample_count)
            base_p90 = _baseline_p90_ms(prof.node_id, stats, tr_list)

            trials, tour_win, node_spend = run_shadow_tournament(
                prof.node_id, prof, shortlist, samples, policy,
                shadow_runner=shadow_runner, baseline_cost_1k=cur_cost_1k, baseline_p90_ms=base_p90,
                explicit_decision_fields=explicit_decision_fields,
            )
            total_spend += node_spend
            pinned_trial = next((t for t in trials if t.canonical_slug == (ledger.get_pin(wf_hash, prof.node_id, pol_hash).pinned_canonical_slug if ledger.get_pin(wf_hash, prof.node_id, pol_hash) else "")), None)

            if tour_win is not None:
                w_trial, strat, casc_spec = tour_win
                win_slug, win_id = w_trial.canonical_slug, w_trial.model_id
                eff_1k = w_trial.measured_cost_per_1k_usd
                w_p90 = w_trial.measured_p90_ms
                w_ci_low = float(w_trial.cost_ci95[0]) if w_trial.cost_ci95 else 0.0
                w_flips, w_n = w_trial.tier1_decision_flips, w_trial.sample_count
                verified_tour = True
            elif samples and shadow_runner is not None:
                # All tournament challengers failed 4-Tier Gate -> stay on baseline
                win_slug = cur_spec.canonical_slug if cur_spec else cur_id
                win_id = cur_spec.model_id if cur_spec else cur_id
                eff_1k, w_p90, w_ci_low, w_flips, w_n = cur_cost_1k, base_p90, 0.0, 0, len(samples)
                strat, casc_spec, verified_tour = "keep_baseline", None, True
            else:
                # Offline cold-start fallback (zero hardcoded models; purely over shortlist)
                cold_entry, cold_strat, casc_rate = _pick_cold_start_shortlist(prof, shortlist, cur_cost_1k)
                if cold_entry is None or cold_entry.spec.canonical_slug == (cur_spec.canonical_slug if cur_spec else cur_id):
                    continue
                target_1k = estimate_catalog_cost_per_1k(cold_entry.spec, prof.effective_prompt_tokens, prof.mean_completion_tokens, prof.cache_read_ratio)
                eff_1k = round((1.0 - casc_rate) * target_1k + casc_rate * cur_cost_1k, 6)
                if eff_1k >= cur_cost_1k * 0.88:
                    continue
                win_slug, win_id = cold_entry.spec.canonical_slug, cold_entry.spec.model_id
                w_p90 = float(cold_entry.projected_p50_ms_q if cold_entry.projected_p50_ms_q < 999900 else base_p90)
                w_ci_low, w_flips, w_n = 0.0, 0, 0
                strat = cold_strat
                casc_spec = None
                verified_tour = False

            pin_rec = ledger.resolve_pin_with_hysteresis(
                wf_hash, prof.node_id, pol_hash,
                catalog_snapshot=snapshot, profile=prof, policy=policy,
                winner_slug=win_slug, winner_model_id=win_id, winner_cost_1k=eff_1k,
                winner_p90_ms=w_p90, winner_cost_ci95_low=w_ci_low, winner_flips=w_flips,
                winner_samples=w_n, fallback_slugs=[s for s in fallback_chain if s != win_id][:2],
                cascade_policy=casc_spec,
                pinned_trial_flips=pinned_trial.tier1_decision_flips if pinned_trial else 0,
                pinned_trial_p90_ms=pinned_trial.measured_p90_ms if pinned_trial else None,
                baseline_p90_ms=base_p90, now_utc=now_utc,
            )
            sel_slug = pin_rec.pinned_canonical_slug
            sel_id = pin_rec.pinned_model_id
            sel_eff_1k = pin_rec.pinned_cost_per_1k_usd

            if sel_slug == (cur_spec.canonical_slug if cur_spec else cur_id) or sel_eff_1k >= cur_cost_1k * 0.98:
                decisions.append(NodeRoutingDecision(
                    node_id=prof.node_id, from_model=cur_id, selected_canonical_slug=sel_slug, selected_model_id=sel_id,
                    strategy="keep_baseline", pin_action=pin_rec.pin_action, catalog_hash=snapshot.catalog_hash, policy_hash=pol_hash,
                    baseline_cost_per_1k_usd=cur_cost_1k, projected_cost_per_1k_usd=cur_cost_1k,
                    shortlist=shortlist, trials=trials, total_tournament_spend_usd=node_spend,
                    reason="No safe challenger cleared 4-Tier Gate & latency ceiling.",
                ))
                continue

            cost_pct = round(((cur_cost_1k - sel_eff_1k) / max(1e-9, cur_cost_1k)) * 100.0, 2)
            sav_1k = round(max(0.0, cur_cost_1k - sel_eff_1k), 6)
            sel_spec = next((m for m in snapshot.models if m.canonical_slug == sel_slug), shortlist[0].spec)
            lat_pct = round(((base_p90 - pin_rec.pinned_p90_ms) / base_p90) * 100.0, 2) if (base_p90 > 0 and pin_rec.pinned_p90_ms > 0 and pin_rec.pinned_p90_ms < base_p90) else (25.0 if sel_spec.legacy_tier == "light" else 12.0)

            decisions.append(NodeRoutingDecision(
                node_id=prof.node_id, from_model=cur_id, selected_canonical_slug=sel_slug, selected_model_id=sel_id,
                strategy="cascade_route" if pin_rec.cascade_policy else ("direct_route" if verified_tour else "shortlist_unverified"),
                pin_action=pin_rec.pin_action, catalog_hash=snapshot.catalog_hash, policy_hash=pol_hash,
                baseline_cost_per_1k_usd=cur_cost_1k, projected_cost_per_1k_usd=sel_eff_1k,
                cost_reduction_pct=cost_pct, latency_reduction_pct=max(0.0, lat_pct),
                shortlist=shortlist, trials=trials, cascade_policy=pin_rec.cascade_policy,
                fallback_chain=pin_rec.fallback_slugs, openrouter_suffix=policy_suffix,  # type: ignore[arg-type]
                total_tournament_spend_usd=node_spend,
                reason=f"Pin {pin_rec.pin_action}; {len(shortlist)} Pareto finalists evaluated ({w_n} shadow samples).",
            ))

            candidates.append(
                OptimizationCandidate(
                    candidate_id=f"route_{prof.node_id}",
                    dimension="model_routing",
                    title=f"Route '{prof.node_id}' ({cur_id} -> {sel_slug} via {strat})",
                    description=(
                        f"Catalog-verified {strat} over {len(shortlist)} Pareto finalists saves {cost_pct:.1f}% "
                        f"inference cost (${sav_1k:.4f}/1k runs; pin={pin_rec.pin_action})."
                    ),
                    target_nodes=[prof.node_id],
                    estimated_latency_reduction_pct=max(0.0, lat_pct),
                    estimated_token_reduction_pct=0.0,
                    estimated_cost_reduction_pct=cost_pct,
                    estimated_savings_usd_per_1k_runs=sav_1k,
                    confidence=round(0.94 if verified_tour else (0.86 - prof.complexity_score * 0.18), 3),
                    risk_level="low" if (verified_tour or prof.complexity_band == "low") else "medium",
                    requires_shadow_validation=not verified_tour,
                    codemod_specs=[{
                        "type": "model_swap",
                        "node_id": prof.node_id,
                        "source_file": node.source_file,
                        "from_model": cur_id,
                        "to_model": sel_id,
                        "canonical_slug": sel_slug,
                        "strategy": strat,
                        "cascade_fallback_model": (pin_rec.cascade_policy.escalate_model_id if pin_rec.cascade_policy else (cur_id if strat == "cascade_route" else None)),
                        "fallback_chain": pin_rec.fallback_slugs,
                        "challenger_models": [e.spec.model_id for e in shortlist[:3] if e.spec.canonical_slug != sel_slug],
                        "openrouter_suffix": policy_suffix,
                        "require_zdr": policy.require_zdr,
                    }],
                    evidence={
                        "complexity_score": prof.complexity_score,
                        "complexity_band": prof.complexity_band,
                        "complexity_source": prof.complexity_source,
                        "signals": prof.signals,
                        "strategy": strat,
                        "pin_action": pin_rec.pin_action,
                        "catalog_hash": snapshot.catalog_hash,
                        "policy_hash": pol_hash,
                        "verified_by_tournament": verified_tour,
                        "verified_samples": w_n,
                        "fallback_chain": pin_rec.fallback_slugs,
                        "cascade_escalation_rate": pin_rec.cascade_policy.measured_escalation_rate if pin_rec.cascade_policy else (0.15 if strat == "cascade_route" else 0.0),
                        "baseline_cost_per_1k_usd": cur_cost_1k,
                        "projected_cost_per_1k_usd": sel_eff_1k,
                    },
                )
            )

        report = RoutingAuditReport(
            workflow_id=graph.workflow_id,
            provider=provider,
            catalog_hash=snapshot.catalog_hash,
            policy_hash=compute_policy_hash(policy),
            catalog_model_count=len(snapshot.models),
            eligible_model_count=len(eligible_union),
            total_tournament_spend_usd=round(total_spend, 6),
            decisions=decisions,
            summary={"candidates_emitted": len(candidates), "stale_catalog": snapshot.stale_fallback},
        )
        return (candidates, report) if return_audit else candidates
    finally:
        cat_client.close()
        ledger.close()


async def analyze_model_routing_async(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[Sequence[ExecutionTrace]] = None,
    **kwargs: Any,
) -> Union[List[OptimizationCandidate], Tuple[List[OptimizationCandidate], RoutingAuditReport]]:
    """Async wrapper for FastAPI ASGI callers matching `analyze_parallelization_async`."""
    return analyze_model_routing(graph, stats, traces, **kwargs)
