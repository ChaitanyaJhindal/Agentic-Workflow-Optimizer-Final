"""Sprint 2 Research-Backed Optimizer & Statistical Gate Verification Suite (Engines 1, 4, 5, 6, 7 + Gate)."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from awo.evaluation.equivalence import clopper_pearson_ci, clopper_pearson_upper_error, paired_bootstrap_ci
from awo.evaluation.gate import GateThresholds, VerificationGate
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ir.models import AgentNode, DataEdge, ExecutionTrace, PromptTemplate, SpanRecord, WorkflowGraph
from awo.mcp.directive_builder import contains_forbidden_ip_terms, translate_candidate_to_directive
from awo.optimizers.agent_prune import analyze_agent_prune
from awo.optimizers.caching import analyze_caching_opportunities, calibrate_vcache_threshold
from awo.optimizers.context_lenses_b import turn_decay_audit
from awo.optimizers.handoff import analyze_data_handoffs
from awo.optimizers.handoff_jsonpath import project_payload_by_jsonpaths
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.optimizers.prompt_opt import analyze_prompt_optimization
from awo.providers.cache import _entity_signature
from awo.reports.context_audit import render_context_audit_markdown
from awo.sandbox.shadow_runner import ShadowSamplePair


def test_vcache_threshold_sweep_false_hit_rejection_and_certified_bound() -> None:
    # 1. Near-identical paraphrased prompts where decision flips -> drops safely to exact_only (tau=1.0)
    bad_texts = [
        "Evaluate invoice routing request for vendor alpha urgent review",
        "Evaluate invoice routing request for vendor alpha standard review",
        "Evaluate invoice routing request for vendor alpha urgent review",
        "Evaluate invoice routing request for vendor alpha standard review",
        "Evaluate invoice routing request for vendor alpha urgent review",
        "Evaluate invoice routing request for vendor alpha standard review",
    ]
    bad_outs = [{"approved": i % 2 == 0, "status": "APPROVE" if i % 2 == 0 else "REJECT"} for i in range(6)]
    cal_bad = calibrate_vcache_threshold(bad_texts, [_entity_signature(t) for t in bad_texts], bad_outs)
    assert cal_bad["false_hits_observed"] == 0
    assert cal_bad["cache_mode"] == "exact_only"
    assert cal_bad["selected_threshold"] == 1.0

    # 2. High-N consistent semantic cluster -> certified vCache bound <= 5%
    wf = WorkflowGraph(workflow_id="vc", name="vc", nodes=[AgentNode(node_id="clf", label="clf", prompt=PromptTemplate(system_prompt="Classify request."))])
    trs: List[ExecutionTrace] = []
    # Build 80 unique queries sharing fixed domain core words (cosine >= 0.84) with zero numeric diffs
    p_a = ("please", "kindly", "do", "now")
    p_b = ("summarize", "outline", "recap", "explain", "describe")
    p_c = ("today", "quickly", "clearly", "concisely", "briefly")
    combos = [(a, b, c) for a in p_a for b in p_b for c in p_c][:80]
    for i, (w_a, w_b, w_c) in enumerate(combos):
        u_txt = (
            f"{w_a} {w_b} standard corporate employee onboarding compliance handbook benefits enrollment "
            f"security training orientation verification checklist documentation policy guidelines procedure {w_c}"
        )
        trs.append(ExecutionTrace(
            trace_id=f"vc_{i}", workflow_id="vc",
            spans=[SpanRecord(
                span_id=f"sp_{i}", node_id="clf", latency_ms=200.0, prompt_tokens=150, completion_tokens=30, cost_usd=0.0005,
                messages=[{"role": "system", "content": "Classify request."}, {"role": "user", "content": u_txt}],
                output_payload={"approved": True, "summary": "ok"},
            )],
        ))
    cands = analyze_caching_opportunities(wf, correlate_static_and_runtime(wf, trs), trs)
    sem_c = next(c for c in cands if c.candidate_id == "cache_semantic_clf")
    assert sem_c.evidence["vcache_certified"] is True
    assert sem_c.evidence["clopper_pearson_upper_error"] <= 0.05
    assert sem_c.codemod_specs[0]["cache_mode"] == "exact_and_semantic"


def test_trace_guided_gepa_evolution_pareto_pool_and_invariants() -> None:
    raw_sys = (
        "You are an expert AI assistant designed to process data thoroughly and accurately.\n"
        "Please ensure that you carefully extract fields customer_name and total_amount for order {order_id} MUST NEVER invent values.\n"
        "In order to pass checks extract fields customer_name and total_amount with strict JSON formatting."
    )
    wf = WorkflowGraph(
        workflow_id="gepa_wf", name="gepa_wf",
        nodes=[AgentNode(
            node_id="ext", label="ext",
            prompt=PromptTemplate(system_prompt=raw_sys, output_schema_fields=["customer_name", "total_amount"]),
            output_fields=["customer_name", "total_amount"],
        )],
    )
    trs = [
        ExecutionTrace(trace_id="g1", workflow_id="gepa_wf", spans=[SpanRecord(span_id="s1", node_id="ext", status="error", error="JSONDecodeError", attempt_index=1, output_payload="bad prose", completion_tokens=50)]),
        ExecutionTrace(trace_id="g2", workflow_id="gepa_wf", spans=[SpanRecord(span_id="s2", node_id="ext", status="ok", output_payload={"customer_name": "A", "total_amount": 10}, completion_tokens=40)]),
    ]
    seen_cards: List[str] = []

    def _mock_reflect(nid: str, prompt: str, signals: Dict[str, Any]) -> str:
        seen_cards.append(str(signals.get("feedback_card") or ""))
        return f"Extract customer_name, total_amount for order {{order_id}} MUST NEVER invent values. strict JSON keys: customer_name, total_amount.\nReturn strictly valid JSON only."

    cands = analyze_prompt_optimization(
        wf, correlate_static_and_runtime(wf, trs), trs,
        reflect_fn=_mock_reflect,
        eval_fn=lambda _n, txt, _s: 0.96 if "valid json only" in txt.lower() else 0.78,
        max_generations=2,
    )
    assert len(cands) == 1
    opt_p = cands[0].codemod_specs[0]["optimized_prompt"]
    assert "{order_id}" in opt_p and "MUST NEVER" in opt_p
    assert "customer_name" in opt_p and "total_amount" in opt_p
    assert seen_cards and "JSONDecodeError" in seen_cards[0]
    assert cands[0].evidence["gepa"]["variants_evaluated"] >= 3
    assert cands[0].evidence["gepa"]["failure_signals_count"] >= 2


def test_agentprune_spatial_shortcuts_broadcast_and_temporal_round_pruning() -> None:
    # Spatial: A -> B -> C + redundant shortcut A -> C, plus validator gate V -> C (protected) and zero-info Z -> C
    wf = WorkflowGraph(
        workflow_id="ap_wf", name="ap_wf",
        nodes=[
            AgentNode(node_id="A", label="A", output_fields=["x"], prompt=PromptTemplate(estimated_prompt_tokens=200)),
            AgentNode(node_id="B", label="B", input_fields=["x"], output_fields=["y"], prompt=PromptTemplate(estimated_prompt_tokens=200)),
            AgentNode(node_id="V", label="V", is_validation_gate=True, output_fields=["ok"], prompt=PromptTemplate(estimated_prompt_tokens=200)),
            AgentNode(node_id="Z", label="Z", output_fields=[], prompt=PromptTemplate(estimated_prompt_tokens=200)),
            AgentNode(node_id="C", label="C", input_fields=["y", "ok"], prompt=PromptTemplate(estimated_prompt_tokens=400)),
            AgentNode(node_id="R", label="R", prompt=PromptTemplate(estimated_prompt_tokens=250)),
        ],
        edges=[
            DataEdge(source_node="A", target_node="B", fields_consumed=["x"]),
            DataEdge(source_node="B", target_node="C", fields_consumed=["y"]),
            DataEdge(source_node="A", target_node="C", fields_consumed=["x"]),
            DataEdge(source_node="V", target_node="C", fields_consumed=["ok"]),
            DataEdge(source_node="Z", target_node="C", fields_consumed=[]),
        ],
    )
    trs: List[ExecutionTrace] = []
    for i in range(4):
        trs.append(ExecutionTrace(
            trace_id=f"ap_{i}", workflow_id="ap_wf",
            spans=[
                SpanRecord(span_id=f"z_{i}", node_id="Z", output_payload={"noise_alpha": f"UNUSED_{i}_VAL"}, latency_ms=100.0, prompt_tokens=100, completion_tokens=80, cost_usd=0.0005),
                SpanRecord(span_id=f"c_{i}", node_id="C", input_payload={"y": "real_y"}, output_payload={"final": "done"}, latency_ms=200.0, prompt_tokens=400, completion_tokens=50, cost_usd=0.001),
                # 4 rounds on R that converge at round 2
                SpanRecord(span_id=f"r1_{i}", node_id="R", attempt_index=0, output_payload={"draft": "v1 initial", "approved": False}, latency_ms=300.0, prompt_tokens=250, completion_tokens=60, cost_usd=0.001),
                SpanRecord(span_id=f"r2_{i}", node_id="R", attempt_index=1, output_payload={"draft": "v2 converged answer", "approved": True}, latency_ms=300.0, prompt_tokens=250, completion_tokens=60, cost_usd=0.001),
                SpanRecord(span_id=f"r3_{i}", node_id="R", attempt_index=2, output_payload={"draft": "v2 converged answer", "approved": True}, latency_ms=300.0, prompt_tokens=250, completion_tokens=60, cost_usd=0.001),
                SpanRecord(span_id=f"r4_{i}", node_id="R", attempt_index=3, output_payload={"draft": "v2 converged answer", "approved": True}, latency_ms=300.0, prompt_tokens=250, completion_tokens=60, cost_usd=0.001),
            ],
        ))
    cands = analyze_agent_prune(wf, correlate_static_and_runtime(wf, trs), trs)
    cids = {c.candidate_id for c in cands}
    assert "topo_edge_prune_A_to_C" in cids
    assert "topo_edge_prune_Z_to_C" in cids
    assert "topo_edge_prune_V_to_C" not in cids  # validation gate protected!
    r_cand = next(c for c in cands if c.candidate_id == "topo_round_cap_R")
    assert r_cand.evidence["recommended_max_rounds"] == 2
    assert r_cand.evidence["rounds_pruned"] == 2


def test_nested_jsonpath_def_use_projection_and_runtime_projector() -> None:
    wf = WorkflowGraph(
        workflow_id="jp_wf", name="jp_wf",
        nodes=[
            AgentNode(node_id="prod", label="prod", output_fields=["invoice"]),
            AgentNode(node_id="cons", label="cons", input_fields=["invoice"], prompt=PromptTemplate(system_prompt="Verify invoice.amount and items[*].sku cleanly.")),
        ],
        edges=[DataEdge(source_node="prod", target_node="cons", fields_consumed=["invoice"])],
    )
    sample_payload = {
        "invoice": {
            "amount": 1200,
            "raw_pdf_pages": "PAGE_DATA_" * 140,
            "items": [{"sku": "SKU-1", "debug_blob": "DBG_" * 150}],
        }
    }
    trs = [ExecutionTrace(
        trace_id=f"j_{i}", workflow_id="jp_wf",
        spans=[
            SpanRecord(span_id=f"p_{i}", node_id="prod", output_payload=sample_payload, latency_ms=200.0, prompt_tokens=200, completion_tokens=200),
            SpanRecord(span_id=f"c_{i}", node_id="cons", input_payload=sample_payload, output_payload={"status": "OK"}, latency_ms=200.0, prompt_tokens=800, completion_tokens=40),
        ],
    ) for i in range(3)]

    cands = analyze_data_handoffs(wf, correlate_static_and_runtime(wf, trs), trs, artifact_byte_threshold=99999)
    nc = next(c for c in cands if c.candidate_id == "handoff_nested_prod_to_cons")
    pruned = nc.evidence["pruned_jsonpaths"]
    retained = nc.evidence["retained_jsonpaths"]
    assert "$.invoice.raw_pdf_pages" in pruned
    assert "$.invoice.items[*].debug_blob" in pruned
    projected = project_payload_by_jsonpaths(sample_payload, retained)
    assert projected["invoice"]["amount"] == 1200
    assert "raw_pdf_pages" not in projected["invoice"]
    assert projected["invoice"]["items"] == [{"sku": "SKU-1"}]


def test_data_driven_optimal_history_window_w_star_and_audit_report() -> None:
    wf = WorkflowGraph(workflow_id="win_wf", name="win_wf", nodes=[AgentNode(node_id="chat", label="chat")])
    # Session with 6 turns: turn 5 calls tool referencing entity introduced at turn 1 -> lag = 4!
    trs: List[ExecutionTrace] = []
    for t_i in range(6):
        msgs = [{"role": "system", "content": "Assist user."}, {"role": "user", "content": f"Step {t_i}"}]
        for prev in range(t_i):
            msgs.append({"role": "assistant", "content": f"```json\n{{\"step\": {prev}, \"blob\": \"{'X'*400}\"}}\n```"})
        out_p = {"anchor_tok": "DOC-9988"} if t_i == 1 else {"note": f"turn_{t_i}"}
        t_calls = [{"name": "fetch_doc", "args": {"id": "DOC-9988"}}] if t_i == 5 else []
        trs.append(ExecutionTrace(
            trace_id=f"w_{t_i}", workflow_id="win_wf", session_id="sess_A", turn_index=t_i,
            spans=[SpanRecord(span_id=f"sp_{t_i}", node_id="chat", session_id="sess_A", turn_index=t_i, prompt_tokens=400 + t_i * 420, messages=msgs, output_payload=out_p, tool_calls=t_calls)],
        ))

    findings = turn_decay_audit(wf, trs)
    assert len(findings) == 1
    tf = findings[0]
    assert tf.optimal_window_w == 4
    assert tf.window_recall_at_w >= 0.95
    assert len(tf.window_curve) >= 4
    assert "W=4" in tf.recommended_action

    # Render audit report and verify Section 5 includes Optimal Window W*
    from awo.ir.context_models import DeepContextAuditReport, TopologyFingerprint
    rep = DeepContextAuditReport(workflow_id="win_wf", topology_fingerprint=TopologyFingerprint(is_multi_turn=True), turn_decay_findings=findings)
    md = render_context_audit_markdown(rep)
    assert "W*=4" in md


def test_clopper_pearson_clustered_bootstrap_gate_and_orchestrator_ip_hygiene() -> None:
    # 1. Exact Clopper-Pearson bounds
    lo, hi = clopper_pearson_ci(59, 59)
    assert 0.93 <= lo < hi == 1.0
    assert clopper_pearson_upper_error(0, 60) < 0.05

    # 2. Clustered bootstrap & Gate CI95 threshold check
    c_ids = ["sess_1"] * 4 + ["sess_2"] * 4 + ["sess_3"] * 4
    pairs = [
        ShadowSamplePair(
            sample_id=f"s_{i}", node_id="n", cluster_id=c_ids[i],
            baseline_output={"approved": True, "val": 100}, optimized_output={"approved": True, "val": 100},
            baseline_latency_ms=1000.0 + (i % 4) * 50.0, optimized_latency_ms=400.0,
            baseline_cost_usd=0.01, optimized_cost_usd=0.004,
            baseline_tokens=500, optimized_tokens=200,
        )
        for i in range(12)
    ]
    _, ci_cl = paired_bootstrap_ci([p.baseline_cost_usd for p in pairs], [p.optimized_cost_usd for p in pairs], cluster_ids=c_ids)
    assert ci_cl[0] > 0.0
    rep_ok = VerificationGate().evaluate("wf", ["c1"], pairs)
    assert rep_ok.passed and rep_ok.clustered_bootstrap_used is True and rep_ok.cluster_count == 3
    assert rep_ok.tier0_pass_ci95_low > 0.70 and rep_ok.decision_flip_rate_ci95_high < 0.25

    # Strict Clopper-Pearson floor rejects tiny sample (N=5 gives lo ~0.478 < 0.90)
    rep_tiny = VerificationGate().evaluate("wf", ["c1"], pairs[:5], thresholds=GateThresholds(min_tier0_ci95_low=0.90))
    assert not rep_tiny.passed

    # 3. Orchestrator conflict checks + MCP FORBIDDEN_IP_TERMS check on Sprint 2 candidates
    wf = WorkflowGraph(
        workflow_id="orch_s2", name="orch_s2",
        nodes=[
            AgentNode(node_id="p", label="p", output_fields=["invoice"]),
            AgentNode(node_id="m", label="m", input_fields=["invoice"]),
            AgentNode(node_id="c", label="c", input_fields=["invoice"], prompt=PromptTemplate(system_prompt="Verify invoice.amount cleanly.")),
        ],
        edges=[
            DataEdge(source_node="p", target_node="m", fields_consumed=["invoice"]),
            DataEdge(source_node="m", target_node="c", fields_consumed=["invoice"]),
            DataEdge(source_node="p", target_node="c", fields_consumed=["invoice"]),
        ],
    )
    payload = {"invoice": {"amount": 50, "big_blob": "B" * 2600}}
    trs = [ExecutionTrace(trace_id=f"o_{i}", workflow_id="orch_s2", spans=[
        SpanRecord(span_id=f"op_{i}", node_id="p", output_payload=payload, latency_ms=200.0, prompt_tokens=200, completion_tokens=300),
        SpanRecord(span_id=f"oc_{i}", node_id="c", input_payload=payload, output_payload={"ok": True}, latency_ms=200.0, prompt_tokens=900, completion_tokens=40),
    ]) for i in range(4)]
    plan = OptimizationOrchestrator().build_plan(wf, correlate_static_and_runtime(wf, trs), trs, use_llm_reasoning=False)
    for cand in plan.candidates:
        d = translate_candidate_to_directive(cand)
        assert contains_forbidden_ip_terms(json.dumps(d)) == []
