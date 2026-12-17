"""
Engine 3 Lossless Speculative Execution & Layer 3 Bounded JEV/LLM Disambiguation (`<= 350L`).
Implements read-only closed-form speculation (`p_hit >= 0.75`, `N >= 5`, >=5% CPM) and
event-loop-safe async + sync ambiguity resolution over <=2400-char evidence cards.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Set, Tuple

from awo.config import run_coro_safely
from awo.indexing.budget_packer import clip_on_line_boundary, minified_json
from awo.ir.models import (
    AgentNode,
    ExecutionTrace,
    OptimizationCandidate,
    SpanRecord,
    WorkflowGraph,
    WorkflowStats,
)
from awo.ir.parallel_models import ParallelismDiagnostics, SpeculativeBranchFinding
from awo.optimizers.parallel_cpm import dag_cpm_ms, measure_wave_timestamp_overlap
from awo.optimizers.parallel_graph import resolve_node_purity_status
from awo.providers.base import BaseLLMProvider, LLMRequest, estimate_cost_usd

_REJECT_TERMS = ("reject", "deny", "block", "abort", "fail", "error", "out_of_scope", "disallowed")
_VERDICT_FIELDS = frozenset({
    "approved", "valid", "status", "decision", "passed", "route", "verdict", "allow", "allowed", "eligible", "ok",
})


def _gate_pass_stats(gate_node: AgentNode, traces: List[ExecutionTrace]) -> Tuple[int, float]:
    spans: List[SpanRecord] = [sp for tr in traces for sp in tr.spans if sp.node_id == gate_node.node_id]
    if spans:
        passed = 0
        for sp in spans:
            if sp.status != "ok":
                continue
            out_s = json.dumps(sp.output_payload, default=str).lower() if sp.output_payload is not None else ""
            bl = str(sp.branch_label or "").lower()
            if isinstance(sp.output_payload, dict) and sp.output_payload.get("approved") is False:
                continue
            if any(t in bl for t in _REJECT_TERMS) or (
                isinstance(sp.output_payload, dict) and any(t in out_s for t in ('"reject"', '"deny"', '"false"', '"fail"'))
            ):
                continue
            passed += 1
        return len(spans), round(passed / len(spans), 4)
    pf = gate_node.metadata.get("parallel_forensics") or {}
    if int(pf.get("total_count") or 0) > 0:
        tot = int(pf["total_count"])
        ok = int(pf.get("pass_count") or 0)
        return tot, round(ok / tot, 4)
    return 0, 0.0


def analyze_speculative_branches(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: List[ExecutionTrace],
    lat_map: Dict[str, float],
    baseline_cpm_ms: float,
    diagnostics: ParallelismDiagnostics,
    *,
    dag_info: Optional[Dict[str, Any]] = None,
    catalog_snapshot: Optional[Any] = None,
) -> List[OptimizationCandidate]:
    """Closed-form lossless speculative overlap (`p_hit >= 0.75`, `N >= 5`, verified_pure, zero non-verdict payload dep, >=5% CPM)."""
    nmap = graph.node_map()
    candidates: List[OptimizationCandidate] = []
    seen_pairs: Set[Tuple[str, str]] = set()
    node_ids = [n.node_id for n in graph.nodes]
    fwd_edges: Set[Tuple[str, str]] = set(dag_info["fwd_edges"]) if dag_info and "fwd_edges" in dag_info else {
        (e.source_node, e.target_node)
        for e in graph.edges
        if e.source_node in nmap and e.target_node in nmap and e.source_node != e.target_node
    }
    e_base_cpm = dag_cpm_ms(node_ids, fwd_edges, lat_map) if fwd_edges else baseline_cpm_ms

    for edge in graph.edges:
        if edge.edge_kind not in ("data_flow", "control_flow") or edge.source_node == edge.target_node:
            continue
        pair = (edge.source_node, edge.target_node)
        if pair in seen_pairs or pair[0] not in nmap or pair[1] not in nmap:
            continue
        seen_pairs.add(pair)

        gate_n, tgt_n = nmap[pair[0]], nmap[pair[1]]
        if not (edge.conditional or gate_n.is_validation_gate):
            continue
        tgt_purity = resolve_node_purity_status(tgt_n)
        pf_tgt = tgt_n.metadata.get("parallel_forensics") or {}
        has_shared_mut = bool(tgt_n.write_fields or pf_tgt.get("shared_state_writes"))
        fid = f"spec_{gate_n.node_id}_to_{tgt_n.node_id}"

        n_obs, p_hit = _gate_pass_stats(gate_n, traces)
        ov_pair, _ = measure_wave_timestamp_overlap([gate_n.node_id, tgt_n.node_id], traces, graph=graph)
        if ov_pair is not None and ov_pair >= 0.50:
            continue
        payload_deps = (
            set(edge.fields_consumed) | (set(gate_n.output_fields) & set(tgt_n.input_fields))
        ) - _VERDICT_FIELDS
        if payload_deps:
            diagnostics.speculative_findings.append(SpeculativeBranchFinding(
                finding_id=fid, gate_node_id=gate_n.node_id, target_node_id=tgt_n.node_id,
                observation_count=n_obs, pass_probability=p_hit, target_purity=tgt_purity,
                accepted=False, rejection_reason=f"Target consumes non-verdict payload {sorted(payload_deps)} from gate.",
            ))
            continue
        if tgt_purity != "verified_pure" or has_shared_mut:
            diagnostics.speculative_findings.append(SpeculativeBranchFinding(
                finding_id=fid, gate_node_id=gate_n.node_id, target_node_id=tgt_n.node_id,
                observation_count=n_obs, pass_probability=p_hit, target_purity=tgt_purity,
                accepted=False, rejection_reason=f"Target purity '{tgt_purity}'/writes forbid speculation.",
            ))
            continue
        if n_obs < 5 or p_hit < 0.75:
            diagnostics.speculative_findings.append(SpeculativeBranchFinding(
                finding_id=fid, gate_node_id=gate_n.node_id, target_node_id=tgt_n.node_id,
                observation_count=n_obs, pass_probability=p_hit, target_purity=tgt_purity,
                accepted=False, rejection_reason=f"Insufficient empirical pass confidence (N={n_obs}, p_hit={p_hit}).",
            ))
            continue

        e_spec_cpm = dag_cpm_ms(node_ids, fwd_edges - {pair}, lat_map) if pair in fwd_edges else e_base_cpm
        raw_cpm_gain = max(0.0, e_base_cpm - e_spec_cpm)
        ev_saved_ms = round(p_hit * raw_cpm_gain, 2)
        cpm_pct = round((ev_saved_ms / max(1.0, max(baseline_cpm_ms, e_base_cpm))) * 100.0, 2)
        if cpm_pct < 5.0:
            diagnostics.speculative_findings.append(SpeculativeBranchFinding(
                finding_id=fid, gate_node_id=gate_n.node_id, target_node_id=tgt_n.node_id,
                observation_count=n_obs, pass_probability=p_hit, expected_latency_saved_ms=ev_saved_ms,
                cpm_reduction_pct=cpm_pct, target_purity=tgt_purity,
                accepted=False, rejection_reason=f"CPM gain {cpm_pct}% < 5.0% threshold.",
            ))
            continue

        ns_tgt = stats.node_stats.get(tgt_n.node_id)
        p_t = int(ns_tgt.mean_prompt_tokens) if ns_tgt and ns_tgt.mean_prompt_tokens > 0 else max(150, tgt_n.prompt.estimated_prompt_tokens or 300)
        c_t = int(ns_tgt.mean_completion_tokens) if ns_tgt and ns_tgt.mean_completion_tokens > 0 else 120
        tgt_model_id = tgt_n.model.model_id or "openai/gpt-oss-120b"
        call_cost = ns_tgt.mean_cost_usd if ns_tgt and ns_tgt.mean_cost_usd > 0 else 0.0
        if call_cost <= 0 and catalog_snapshot is not None:
            from awo.providers.openrouter_catalog import estimate_catalog_cost_per_1k
            cat_m = next((m for m in getattr(catalog_snapshot, "models", []) if m.model_id == tgt_model_id or m.canonical_slug == tgt_model_id), None)
            if cat_m is not None:
                call_cost = estimate_catalog_cost_per_1k(cat_m, p_t, c_t) / 1000.0
        if call_cost <= 0:
            call_cost = estimate_cost_usd(tgt_model_id, p_t, c_t)
        extra_1k = round((1.0 - p_hit) * call_cost * 1000.0, 6)
        wf_cost = max(1e-9, stats.mean_cost_usd or sum(s.mean_cost_usd for s in stats.node_stats.values()) or call_cost * 2.0)
        cost_delta_pct = -round(((1.0 - p_hit) * call_cost / wf_cost) * 100.0, 2)

        diagnostics.speculative_findings.append(SpeculativeBranchFinding(
            finding_id=fid, gate_node_id=gate_n.node_id, target_node_id=tgt_n.node_id,
            observation_count=n_obs, pass_probability=p_hit, expected_latency_saved_ms=ev_saved_ms,
            cpm_reduction_pct=cpm_pct, extra_cost_usd_per_1k_runs=extra_1k,
            target_purity=tgt_purity, accepted=True,
        ))
        candidates.append(OptimizationCandidate(
            candidate_id=f"parallel_spec_{gate_n.node_id}_{tgt_n.node_id}",
            dimension="parallelization",
            title=f"Speculative read-only overlap: launch '{tgt_n.node_id}' alongside '{gate_n.node_id}' (p_hit={p_hit:.2f})",
            description=(
                f"Read-only pure step '{tgt_n.node_id}' can execute in isolated scratch memory while '{gate_n.node_id}' runs "
                f"(N={n_obs}, p_hit={p_hit:.2f}), cutting {ev_saved_ms:.0f}ms expected critical path (-{cpm_pct:.1f}%) for +${extra_1k:.4f}/1k runs."
            ),
            target_nodes=[gate_n.node_id, tgt_n.node_id],
            estimated_latency_reduction_pct=cpm_pct,
            estimated_token_reduction_pct=0.0,
            estimated_cost_reduction_pct=cost_delta_pct,
            estimated_savings_usd_per_1k_runs=-extra_1k,
            confidence=round(min(0.92, 0.65 + p_hit * 0.28), 2),
            risk_level="medium",
            requires_shadow_validation=True,
            codemod_specs=[{
                "type": "speculative_readonly_overlap",
                "gate_node_id": gate_n.node_id,
                "target_node_id": tgt_n.node_id,
                "source_files": sorted({n.source_file for n in (gate_n, tgt_n) if n.source_file}),
            }],
            evidence={
                "subtype": "speculative_readonly_overlap",
                "gate_node_id": gate_n.node_id,
                "target_node_id": tgt_n.node_id,
                "observation_count": n_obs,
                "pass_probability": p_hit,
                "expected_latency_saved_ms": ev_saved_ms,
                "extra_cost_usd_per_1k_runs": extra_1k,
                "target_purity": tgt_purity,
                "purity_verified": True,
            },
        ))
    return candidates


async def disambiguate_ambiguities_bounded_async(
    graph: WorkflowGraph,
    candidates: List[OptimizationCandidate],
    diagnostics: ParallelismDiagnostics,
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
) -> None:
    """Layer 3 bounded JEV/LLM resolver (<=2400-char card); never overrides requires_shadow_validation=True."""
    if not use_llm_reasoning or llm_provider is None:
        return
    nmap = graph.node_map()
    ambiguous = [
        c for c in candidates
        if any(resolve_node_purity_status(nmap[nid]) == "unknown_opaque" for nid in c.target_nodes if nid in nmap)
    ][:4]
    if not ambiguous:
        return

    diagnostics.llm_disambiguation_used = True
    diagnostics.layer3_model_provider = getattr(llm_provider, "provider_name", "llm_provider")
    for cand in ambiguous:
        nodes_meta = [
            {
                "node_id": nid,
                "inputs": nmap[nid].input_fields[:8],
                "outputs": nmap[nid].output_fields[:8],
                "tools": [t.name for t in nmap[nid].tools[:6]],
                "purity": resolve_node_purity_status(nmap[nid]),
            }
            for nid in cand.target_nodes if nid in nmap
        ]
        card = clip_on_line_boundary(minified_json({"candidate_id": cand.candidate_id, "nodes": nodes_meta}), 2400)
        parsed: Optional[Dict[str, Any]] = None
        try:
            if hasattr(llm_provider, "call_jev"):
                jev = await llm_provider.call_jev(
                    {"evidence_card": json.loads(card)},
                    {"safe_to_parallelize_pending_gate": {"type": "noul", "instructions": "Return false if steps mutate overlapping external state."}},
                )
                ans = next(iter((jev.get("answers") or {}).values()), {})
                prob = float((ans.get("probabilities") or {}).get("true", 0.5))
                if prob >= 0.85 or prob <= 0.15:
                    parsed = {"possible_conflict": prob <= 0.15, "note": "JEV semantic disambiguation applied."}
            if parsed is None:
                resp = await llm_provider.complete(LLMRequest(
                    messages=[
                        {"role": "system", "content": 'Assess external side-effect overlap risk. Return JSON: {"possible_conflict":bool,"note":str}.'},
                        {"role": "user", "content": card},
                    ],
                    model=getattr(getattr(llm_provider, "settings", None), "openrouter_fast_model", None),
                    temperature=0.0,
                    max_tokens=180,
                    response_format={"type": "json_object"},
                ))
                parsed = json.loads(resp.content.strip())
        except Exception:
            parsed = None

        if isinstance(parsed, dict):
            cand.evidence["layer3_note"] = str(parsed.get("note") or "Disambiguated")[:160]
            if parsed.get("possible_conflict"):
                cand.risk_level = "medium"
                cand.evidence["layer3_conflict_warning"] = True
        cand.requires_shadow_validation = True
        if cand.evidence.get("purity_verified") is False or any(
            resolve_node_purity_status(nmap[nid]) != "verified_pure" for nid in cand.target_nodes if nid in nmap
        ):
            cand.evidence["purity_verified"] = False


def disambiguate_ambiguities_bounded(
    graph: WorkflowGraph,
    candidates: List[OptimizationCandidate],
    diagnostics: ParallelismDiagnostics,
    *,
    llm_provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
) -> None:
    """Synchronous wrapper safe inside or outside an active event loop (Fix 3)."""
    if not use_llm_reasoning or llm_provider is None:
        return
    try:
        run_coro_safely(
            disambiguate_ambiguities_bounded_async(
                graph, candidates, diagnostics, llm_provider=llm_provider, use_llm_reasoning=use_llm_reasoning
            )
        )
    except Exception:
        pass
