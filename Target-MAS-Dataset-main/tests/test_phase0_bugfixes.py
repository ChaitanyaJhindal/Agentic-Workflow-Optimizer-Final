"""
Isolated regression tests for every Phase 0 bug fix (0.1 through 0.11).
Each test verifies a single bug fix independently with zero live API calls.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List

import pytest

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


def test_bug01_no_double_counting_and_event_keys(tmp_path: Path):
    """Bug 0.1: Workflow token/cost totals must equal exact sum of agents (no 2x add) and emit UI alias keys."""
    from optimization_agent.sandbox.manager import SandboxManager
    from optimization_agent.sandbox.runtime.runner import SandboxWorkflowRunner

    agents_dir = tmp_path / "Agents"
    wf_dir = agents_dir / "tiny_wf"
    wf_dir.mkdir(parents=True)
    (wf_dir / "a1.py").write_text('AGENT_ID = "a1"\nROLE = "R1"\nGOAL = "G1"\nBACKSTORY = "B1"\n', encoding="utf-8")
    (wf_dir / "a2.py").write_text('AGENT_ID = "a2"\nROLE = "R2"\nGOAL = "G2"\nBACKSTORY = "B2"\n', encoding="utf-8")
    (wf_dir / "workflow.json").write_text(
        json.dumps({
            "workflow_name": "tiny_wf",
            "baseline_model": "openai/gpt-oss-120b",
            "execution_order": ["a1", "a2"],
            "agents": [
                {"agent_id": "a1", "role": "R1", "dependencies": [], "input_fields": ["x"], "output_fields": ["y"]},
                {"agent_id": "a2", "role": "R2", "dependencies": ["a1"], "input_fields": ["y"], "output_fields": ["z"]},
            ],
        }),
        encoding="utf-8",
    )

    mgr = SandboxManager(agents_base_dir=agents_dir, experiments_base_dir=tmp_path / "exp")
    env = mgr.prepare_sandbox(
        {
            "workflow_id": "tiny_wf",
            "approval_status": "approved",
            "approved_candidate_ids": ["P1"],
            "approved_candidates": [{"candidate_id": "P1", "dimension": "prompt_optimization", "target_agents": ["a1"]}],
        },
        experiment_id="exp_bug01",
    )

    events: List[Dict[str, Any]] = []

    def _mock_llm(aid, model_id, sys_p, usr_p, inp):
        return {
            "output": {"ok": aid},
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "tokens": 150,
            "assigned_key_identifier": "MOCK",
            "mode": "live_llm_execution",
        }

    runner = SandboxWorkflowRunner(llm_callable=_mock_llm, event_callback=events.append)
    res = runner.run_variant(env, variant="optimized", sample_inputs=[{"x": 1}])
    assert res["execution_passed"] is True
    tr = res["traces"][0]
    assert tr["prompt_tokens"] == 200
    assert tr["completion_tokens"] == 100
    assert tr["total_tokens"] == 300
    assert tr["prompt_tokens"] + tr["completion_tokens"] == tr["total_tokens"]
    sum_agent_cost = sum(a["estimated_cost_usd"] for a in tr["agent_executions"])
    assert abs(tr["estimated_cost_usd"] - sum_agent_cost) < 1e-8

    completed_evs = [e for e in events if e["event_type"] == "agent_completed"]
    assert len(completed_evs) == 2
    for ev in completed_evs:
        p = ev["payload"]
        assert p["tokens"] == 150 and p["total_tokens"] == 150
        assert p["latency_seconds"] == p["duration_seconds"]


def test_bug02_save_run_result_threadsafe_trackers_and_settings_get_llm(tmp_path: Path, monkeypatch):
    """Bug 0.2: save_run_result works, trackers are thread-safe, settings.get_llm accepts api_key."""
    import common.agent_runner as ar
    from common.metrics import MetricsTracker
    from common.settings import get_llm

    # 1. save_run_result returns existing file path (no NameError)
    monkeypatch.setattr(ar, "RUNS_DIR", tmp_path / "runs")
    (tmp_path / "runs").mkdir(parents=True, exist_ok=True)
    res_obj = ar.WorkflowExecutionResult(
        workflow_name="incident_triage",
        run_id="run_bug02_test",
        status="SUCCESS",
        execution_order=["intake_agent"],
        agent_durations={"intake_agent": 0.5},
        total_duration_seconds=0.5,
        agent_count=1,
        llm_call_count=1,
        token_usage={"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15, "is_available": True},
    )
    saved_path = ar.save_run_result(res_obj)
    assert saved_path.exists()
    assert json.loads(saved_path.read_text(encoding="utf-8"))["run_id"] == "run_bug02_test"

    # 2. RunMetricsTracker thread safety
    rt = ar.RunMetricsTracker()
    def _worker():
        for _ in range(50):
            rt.record_usage(10, 5, 15)
    threads = [threading.Thread(target=_worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    snap = rt.snapshot()
    assert snap["llm_call_count"] == 400
    assert snap["token_usage"]["total_tokens"] == 6000

    # 3. MetricsTracker parallel agent tracking
    mt = MetricsTracker("parallel_wf", run_id="run_mt_par")
    mt.start_agent("a1", "Agent 1")
    mt.start_agent("a2", "Agent 2")
    mt.finish_agent(tokens=100, prompt_tokens=60, completion_tokens=40, agent_id="a1")
    mt.finish_agent(tokens=200, prompt_tokens=120, completion_tokens=80, agent_id="a2")
    rec = mt.finalize(runs_base_dir=str(tmp_path / "runs_b"))
    assert len(rec.agent_metrics) == 2
    assert {m.agent_id for m in rec.agent_metrics} == {"a1", "a2"}

    # 4. settings.get_llm(api_key=...) does not raise TypeError
    llm = get_llm(api_key="gsk_test_dummy_key_1234567890")
    assert llm is not None


def test_bug03_target_workflow_deterministic_logic(monkeypatch):
    """Bug 0.3: approval_recommendation, policy_retrieval, and stock_policy prompt formatting."""
    from Agents.invoice_processing.approval_recommendation_agent import deterministic_recommendation_rule
    from Agents.customer_support.policy_retrieval_agent import deterministic_policy_retrieval
    import Agents.inventory_replenishment.stock_policy_agent as stock_mod

    # 3a: nested workflow.py stage_evidence keys must trigger rejected / needs_review
    nested_dup = {
        "validation": {"deterministic_audit": {"is_arithmetic_valid": True}},
        "po_matching": {"deterministic_match": {"match_status": "EXACT_MATCH"}},
        "policy_compliance": {"deterministic_compliance": {"is_compliant": True, "violations": []}},
        "duplicate_detection": {"deterministic_duplicates": {"is_duplicate": True, "exact_matches": [{"id": "1"}]}},
    }
    assert deterministic_recommendation_rule(nested_dup)["recommended_outcome"] == "rejected"

    nested_po_miss = {
        "validation": {"deterministic_audit": {"is_arithmetic_valid": True}},
        "po_matching": {"deterministic_match": {"match_status": "PO_NOT_FOUND"}},
        "policy_compliance": {"deterministic_compliance": {"is_compliant": True, "violations": []}},
        "duplicate_detection": {"deterministic_duplicates": {"is_duplicate": False, "exact_matches": [], "potential_matches": []}},
    }
    assert deterministic_recommendation_rule(nested_po_miss)["recommended_outcome"] == "needs_review"

    # 3b: underscore category names must match space-separated policies
    for cat in ("account_access", "technical_failure", "delivery", "billing", "refund_request"):
        pol = deterministic_policy_retrieval(cat)
        assert len(pol["matched_policies"]) >= 1, f"Expected policy match for '{cat}'"

    # 3c: stock_policy prompt must interpolate status_note cleanly without literal Python ternary
    captured = {}
    def _fake_run_agent_task(**kwargs):
        captured["task_description"] = kwargs["task_description"]
        return {"ok": True}

    monkeypatch.setattr(stock_mod, "run_agent_task", _fake_run_agent_task)
    stock_mod.run_stock_policy(
        {"sku_id": "SKU-1", "warehouse_id": "WH-1", "current_stock": 10, "reserved_stock": 5, "incoming_stock": 0, "reorder_threshold": 20, "safety_stock": 5},
        agent=object(),
    )
    assert "if replenishment_needed else" not in captured["task_description"]
    assert "Current stock is below reorder threshold" in captured["task_description"]


def test_bug04_phase_a_indexing_and_ablation_equivalence(tmp_path: Path, monkeypatch):
    """Bug 0.4: Ablation table shows L1/L2/Flips and single-winner Phase A matches sole_dim row."""
    import optimization_agent.sandbox.experiment as exp_mod
    from optimization_agent.sandbox.reports import generate_ablation_suite_reports

    # 1. Ablation _build_ablation_comparison_rows + markdown table columns
    dim_res = {
        "execution_results": {"applied_candidate_ids": ["H1"]},
        "runtime_results": {"runs_executed": 2, "successful_runs": 2, "groq_api_calls": 2},
        "evaluation_results": {
            "baseline_metrics": {"total_runs": 2, "successful_runs": 2, "mean_latency_seconds": 4.0, "mean_tokens": 200, "mean_cost_usd_catalog_normalized": 0.002, "structural_validity_pass_rate_pct": 100.0},
            "optimized_metrics": {"mean_latency_seconds": 2.0, "mean_tokens": 100, "mean_cost_usd_catalog_normalized": 0.001, "structural_validity_pass_rate_pct": 100.0},
            "comparison": {
                "mean_workflow_latency": {"improvement_pct": 50.0},
                "total_tokens": {"improvement_pct": 50.0},
                "execution_cost": {"improvement_pct_catalog_normalized": 50.0},
            },
        },
        "equivalence_evaluation": {
            "structural_decision_score": 0.98,
            "semantic_cosine_similarity": 0.94,
            "decision_flip_count": 0,
        },
        "final_experiment_assessment": {"status": "PASSED"},
        "json_report_path": "r.json",
        "markdown_report_path": "r.md",
    }
    rows = exp_mod._build_ablation_comparison_rows(
        {"runs_executed": 2, "successful_runs": 2},
        dim_res["evaluation_results"],
        {"handoff_efficiency": dim_res},
        None,
    )
    opt_row = next(r for r in rows if r["label"] == "handoff_efficiency")
    assert opt_row["structural_decision_score"] == 0.98
    assert opt_row["semantic_cosine_similarity"] == 0.94
    assert opt_row["decision_flip_count"] == 0

    rep = generate_ablation_suite_reports(
        tmp_path / "suite",
        {
            "suite_id": "s1",
            "workflow_id": "wf_x",
            "selected_dimensions": None,
            "executed_dimensions": ["handoff_efficiency"],
            "skipped_dimensions": [],
            "include_combined": False,
            "num_runs": 2,
            "baseline_runtime_results": {"source": "hist", "execution_mode": "hist", "re_executed": False, "groq_api_calls": 0, "fixed_baseline_reference_id": "b1", "matched_input_count": 2, "unmatched_input_count": 0},
            "comparison_rows": rows,
        },
    )
    md_text = Path(rep["markdown_report_path"]).read_text(encoding="utf-8")
    assert "L1 Structural" in md_text and "L2 Semantic" in md_text and "Decision Flips" in md_text
    assert "0.98" in md_text and "0.94" in md_text

    # 2. Single-winner Phase A indexing when _PHASE_A_DIMENSIONS[0] fails and [1] passes
    dim0, dim1 = exp_mod._PHASE_A_DIMENSIONS[0], exp_mod._PHASE_A_DIMENSIONS[1]
    orig_dir = tmp_path / "orig_wf"
    orig_dir.mkdir()
    (orig_dir / "workflow.json").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(exp_mod, "resolve_original_workflow_dir", lambda wf_id, agents_base_dir=None: orig_dir)
    monkeypatch.setattr(
        exp_mod,
        "load_historical_baseline_evidence",
        lambda *a, **kw: {
            "fixed_baseline_reference_id": "base_1",
            "matched_input_count": 1,
            "unmatched_input_count": 0,
            "traces": [
                {
                    "input_record": {"x": 1},
                    "input_dataset_hash": "h1",
                    "final_output": {"decision": "approve"},
                    "agent_executions": [{"agent_id": "a1", "output": {"decision": "approve"}}],
                }
            ],
        },
    )

    runner = exp_mod.SandboxExperimentRunner(experiments_base_dir=tmp_path / "exps")

    def _fake_run(scoped, *, experiment_id=None, **kwargs):
        dims = [c["dimension"] for c in scoped["approved_candidates"]]
        passed = dim1 in dims and dim0 not in dims
        return {
            "experiment_id": experiment_id,
            "execution_results": {
                "modification_applied": True,
                "applied_candidate_ids": [c["candidate_id"] for c in scoped["approved_candidates"]],
                "candidate_results": [],
            },
            "validation_results": {"validation_passed": True},
            "runtime_results": {
                "execution_passed": passed,
                "runs_executed": 1,
                "successful_runs": 1 if passed else 0,
                "concurrent_waves_executed": [["a1"]] if passed else [],
                "traces": [
                    {
                        "input_record": {"x": 1},
                        "input_dataset_hash": "h1",
                        "final_output": {"decision": "approve" if passed else "reject"},
                        "agent_executions": [{"agent_id": "a1", "output": {"decision": "approve" if passed else "reject"}}],
                    }
                ],
            },
            "evaluation_results": {
                "baseline_metrics": {"total_runs": 1, "successful_runs": 1, "mean_latency_seconds": 5.0, "mean_tokens": 100, "mean_cost_usd_catalog_normalized": 0.001, "schema_validation_passed": True},
                "optimized_metrics": {"mean_latency_seconds": 2.5 if passed else 9.0, "mean_tokens": 50, "mean_cost_usd_catalog_normalized": 0.0005, "schema_validation_passed": True},
                "comparison": {
                    "mean_workflow_latency": {"improvement_pct": 50.0 if passed else -80.0},
                    "median_workflow_latency": {"improvement_pct": 50.0 if passed else -80.0},
                    "total_tokens": {"improvement_pct": 50.0 if passed else 0.0},
                    "execution_cost": {"improvement_pct_catalog_normalized": 50.0 if passed else 0.0},
                },
            },
            "json_report_path": "j",
            "markdown_report_path": "m",
        }

    monkeypatch.setattr(runner, "run", _fake_run)
    monkeypatch.setattr(exp_mod, "generate_two_phase_study_reports", lambda d, p: {"json_report_path": "j", "markdown_report_path": "m", "study_report": {}, "study_markdown_report": ""})

    scope = {
        "workflow_id": "wf_x",
        "approval_status": "approved",
        "approved_candidate_ids": ["C0", "C1"],
        "approved_candidates": [
            {"candidate_id": "C0", "dimension": dim0, "target_agents": ["a1"]},
            {"candidate_id": "C1", "dimension": dim1, "target_agents": ["a1"]},
        ],
    }
    study = runner.run_two_phase_optimization_study(
        scope,
        study_id="study_bug04",
        selected_variable_dimensions=[],
        num_runs=1,
        evaluation_mode="equivalence",
        equivalence_criteria={"min_structural_decision_score": 0.8, "min_semantic_cosine": 0.8, "max_decision_flips": 0},
    )
    assert study["fixed_optimization_foundation"] == [dim1]
    assert study["phase_a_foundation"]["fixed_foundation_row"]["dimension"] == dim1
    assert study["phase_a_foundation"]["fixed_foundation_row"]["applied_candidate_ids"] == ["C1"]


def test_bug05_conflict_detection_handoff_and_parallel():
    """Bug 0.5: Detect consolidation_handoff_conflict (deduped) and overlapping_parallel_group."""
    from optimization_agent.sandbox.candidate_router import detect_conflicts

    cands = [
        {"candidate_id": "CONS_1", "dimension": "agent_consolidation", "target_agents": ["a1", "a2"]},
        {
            "candidate_id": "HAND_1",
            "dimension": "communication_data_handoff",
            "target_agents": ["a1", "a2"],
            "supporting_evidence": {"producer_agent": "a1", "consumer_agent": "a2"},
        },
        {"candidate_id": "PAR_1", "dimension": "workflow_parallelization", "target_agents": ["a3", "a4"]},
        {"candidate_id": "PAR_2", "dimension": "workflow_parallelization", "target_agents": ["a4", "a5"]},
        {"candidate_id": "PAR_3", "dimension": "workflow_parallelization", "target_agents": ["a6", "a7"]},
    ]
    conflicts, reasons = detect_conflicts(cands)
    types = [c["conflict_type"] for c in conflicts]
    assert types.count("consolidation_handoff_conflict") == 1
    assert types.count("overlapping_parallel_group") == 1
    assert "CONS_1" in reasons and "HAND_1" in reasons
    assert "PAR_1" in reasons and "PAR_2" in reasons
    assert "PAR_3" not in reasons


def test_bug06_equivalence_none_ids_and_list_order():
    """Bug 0.6: Explicit None in from_dict, non-decision ID/code exclusion, explicit_decision_fields, canonical lists."""
    from optimization_agent.sandbox.evaluation.equivalence_evaluator import (
        EquivalenceAcceptanceCriteria,
        _is_decision_leaf,
        compute_structural_decision_equivalence,
    )

    # 1. Explicit None disables threshold instead of falling back to defaults
    crit = EquivalenceAcceptanceCriteria.from_dict({"max_decision_flips": None, "min_llm_judge_score": None})
    assert crit.max_decision_flips is None
    assert crit.min_llm_judge_score is None
    assert crit.min_structural_decision_score == 0.75

    # 2. Non-decision IDs / codes / UUIDs / ISO dates are excluded; explicit_decision_fields overrides
    assert _is_decision_leaf("invoice_id", "INV-001") is False
    assert _is_decision_leaf("reference", "PO_456") is False
    assert _is_decision_leaf("created_at", "2026-12-10T10:00:00Z") is False
    assert _is_decision_leaf("uuid", "550e8400-e29b-41d4-a716-446655440000") is False
    assert _is_decision_leaf("decision_code", "APPROVE", explicit_decision_fields={"decision_code"}) is True

    # 3. Unordered primitive/dict lists & ID differences don't produce false decision flips
    base = {
        "invoice_id": "INV-001",
        "trace_id": "550e8400-e29b-41d4-a716-446655440000",
        "decision": "APPROVE",
        "tags": ["tax", "fee"],
        "checks": [{"name": "b", "ok": True}, {"name": "a", "ok": True}],
    }
    opt = {
        "invoice_id": "INV-002",
        "trace_id": "660e8400-e29b-41d4-a716-446655440111",
        "decision": "APPROVE",
        "tags": ["fee", "tax"],
        "checks": [{"name": "a", "ok": True}, {"name": "b", "ok": True}],
    }
    res = compute_structural_decision_equivalence(base, opt)
    assert res["decision_flip_count"] == 0
    assert res["layer1_score"] == 1.0


def test_bug07_baseline_loader_keys_and_model_pricing(tmp_path: Path):
    """Bug 0.7: Match priority keys (employee_id/case_id/competitor_id/doc_id/runbook_id) and use trace-actual models."""
    from optimization_agent.model_selection.groq_catalog import MODEL_CATALOG
    from optimization_agent.sandbox.evaluation.baseline_loader import (
        _compute_historical_metrics,
        _match_one_trace_to_dataset,
    )

    # 1. Domain priority_keys matching without falling back to empty
    dataset_index = {
        "kind": "generic",
        "records": [
            {"competitor_id": "COMP-2", "name": "Beta"},
            {"employee_id": "EMP-7", "name": "Alice"},
        ],
    }
    matched_inp, err = _match_one_trace_to_dataset({"employee_id": "EMP-7"}, dataset_index)
    assert err == "" and matched_inp is not None and matched_inp["name"] == "Alice"

    matched_comp, err2 = _match_one_trace_to_dataset({"competitor_id": "COMP-2"}, dataset_index)
    assert err2 == "" and matched_comp is not None and matched_comp["name"] == "Beta"

    # 2. Trace/agent-actual model catalog cost (not always 120b)
    small_model = "openai/gpt-oss-20b"
    assert small_model in MODEL_CATALOG
    small_spec = MODEL_CATALOG[small_model]
    traces = [
        {
            "run_id": "r1",
            "status": "SUCCESS",
            "duration_seconds": 1.0,
            "prompt_tokens": 100_000,
            "completion_tokens": 50_000,
            "total_tokens": 150_000,
            "agent_executions": [
                {
                    "agent_id": "a1",
                    "model": small_model,
                    "prompt_tokens": 100_000,
                    "completion_tokens": 50_000,
                    "tokens": 150_000,
                }
            ],
        }
    ]
    metrics = _compute_historical_metrics(
        wf_id="wf_bug07",
        trace_dir=str(tmp_path),
        matched_traces=traces,
        fixed_ref_id="ref_bug07",
        matched_hashes=["h1"],
        matched_count=1,
        unmatched_count=0,
        excluded_records=[],
    )
    expected_cost = round(
        (100_000.0 / 1_000_000.0) * float(small_spec["input_price_per_million_usd"])
        + (50_000.0 / 1_000_000.0) * float(small_spec["output_price_per_million_usd"]),
        6,
    )
    assert abs(metrics["mean_cost_usd_catalog_normalized"] - expected_cost) < 1e-9


def test_bug08_ast_assigned_to_and_aggregator_fields():
    """Bug 0.8: AST call assigned_to is populated without duplicates, and aggregator reads modern keys."""
    from evidence_aggregation.aggregator import EvidenceAggregator
    from ingestion.ast_parser import ASTParser

    code = """
def run(x):
    res = helper(inner(x))
    return res
"""
    mod = ASTParser().parse_source(code, file_path="wf.py")
    fn = mod.functions["run"]
    assert len(mod.all_calls) == 2
    assert len(fn.calls) == 2
    outer = [c for c in fn.calls if c.func_name == "helper"][0]
    inner_c = [c for c in fn.calls if c.func_name == "inner"][0]
    assert outer.assigned_to == "res"
    assert inner_c.assigned_to is None
    assert fn.assignments[0].call_info is outer

    agg = EvidenceAggregator()
    ctx = agg._build_static_context(
        {
            "source_inventory": {"files": [{"path": "Agents/wf/workflow.py"}]},
            "agent_details": [
                {
                    "agent_id": "a1",
                    "tasks": [{"task_id": "t_screen", "description": "Screen candidate"}],
                }
            ],
            "outer_workflow_flow": {
                "execution_steps": [{"agent": "a1", "step": 1}],
                "conditional_branches": [{"condition": "score > 0.5", "start_line": 10}],
            },
            "dependency_graph": {"edges": [{"from": "a1", "to": "a2"}]},
        }
    )
    assert ctx.source_files == ["Agents/wf/workflow.py"]
    assert ctx.agents[0].tasks[0].task_name == "t_screen"
    assert len(ctx.invocation_relationships) == 2
    assert ctx.conditional_branches == [{"condition": "score > 0.5", "start_line": 10}]


def test_bug09_tier1_parallel_two_agent_chain_and_empirical_report(tmp_path: Path, capsys):
    """Bug 0.9: Low-risk parallel stays Tier 1, 2-agent chain preserved when <=75%, empirical report impact, cmd_ast_analyze."""
    from types import SimpleNamespace
    import main as cli_main
    from optimization_agent.consolidation.segmentation import segment_sequential_chain
    from optimization_agent.report import generate_json_report
    from optimization_agent.tradeoff import TradeoffEvaluator

    # 1. Low-risk parallelization with Medium complexity stays Tier 1
    out = TradeoffEvaluator().evaluate_candidates([
        {
            "candidate_id": "PAR_1",
            "dimension": "workflow_parallelization",
            "requires_validation": False,
            "supporting_evidence": {"wave": ["a1", "a2"]},
            "tradeoffs_and_risks": {
                "output_quality_risk": "Low",
                "implementation_complexity": "Medium",
            },
        }
    ])
    assert [c["candidate_id"] for c in out["tier_classifications"]["tier_1"]] == ["PAR_1"]

    # 2. 2-agent chain [40, 60] (max <= 75%) is preserved instead of split into singletons
    seg = segment_sequential_chain(
        ["a1", "a2"],
        {
            "a1": {"mean_prompt_tokens": 200.0, "mean_completion_tokens": 200.0, "observation_count": 5},
            "a2": {"mean_prompt_tokens": 400.0, "mean_completion_tokens": 200.0, "observation_count": 5},
        },
        chain_id="chain_2",
    )
    assert len(seg["groups"]) == 1
    assert seg["groups"][0]["agent_ids"] == ["a1", "a2"]
    assert seg["groups"][0]["segmentation_reason"] == "two_agent_chain_preserved"

    # When dominant agent exceeds 75% (e.g., [15, 85]), splitting still occurs
    seg_dom = segment_sequential_chain(
        ["a1", "a2"],
        {
            "a1": {"mean_prompt_tokens": 100.0, "mean_completion_tokens": 50.0, "observation_count": 5},
            "a2": {"mean_prompt_tokens": 600.0, "mean_completion_tokens": 250.0, "observation_count": 5},
        },
        chain_id="chain_dom",
    )
    assert len(seg_dom["groups"]) == 2

    # 3. Empirical projected_cumulative_impact: 0.0 on empty candidates, empirical when candidates present
    empty_rep = generate_json_report({"workflow_id": "wf0", "optimization_candidates": [], "tier_classifications": {}}, "MASK")
    emp_zero = empty_rep["executive_summary"]["projected_cumulative_impact"]
    assert emp_zero["estimated_critical_path_latency_reduction_pct"] == 0.0
    assert emp_zero["estimated_total_token_reduction_pct"] == 0.0
    assert emp_zero["estimated_operational_cost_reduction_pct"] == 0.0

    cands = [
        {
            "candidate_id": "P1",
            "dimension": "workflow_parallelization",
            "expected_benefit": {"latency_savings_pct": 40.0},
        },
        {
            "candidate_id": "M1",
            "dimension": "model_selection",
            "expected_benefit": {"latency_savings_pct": 10.0, "cost_savings_pct": 50.0},
        },
        {
            "candidate_id": "H1",
            "dimension": "communication_data_handoff",
            "expected_benefit": {"tokens_saved_per_handoff": 100},
        },
    ]
    cand_rep = generate_json_report(
        {
            "workflow_id": "wf1",
            "latency_metrics": {"workflow_latency": {"mean_seconds": 10.0}},
            "token_metrics": {"workflow_tokens": {"mean_tokens": 1000}},
            "cost_metrics": {"workflow_cost": {"mean_cost_usd": 0.1}},
            "optimization_candidates": cands,
            "tier_classifications": {"tier_1": [cands[0]], "tier_2": [cands[1], cands[2]], "tier_3": []},
        },
        "MASK",
    )
    impact = cand_rep["executive_summary"]["projected_cumulative_impact"]
    assert impact["estimated_critical_path_latency_reduction_pct"] == 46.0
    assert impact["estimated_total_token_reduction_pct"] == 10.0
    assert impact["estimated_operational_cost_reduction_pct"] == 55.0

    # 4. cmd_ast_analyze works without ImportError (monkeypatching process_workflow so repo files aren't rewritten)
    import ingestion.orchestrator as orch_mod
    fake_rep = SimpleNamespace(
        workflow_id="wf_demo", status="completed", output_path="x.json",
        identified_agents=3, invoked_agents=3, total_tasks=3, total_dependencies=2, error_message=None,
    )
    orig_disc = orch_mod.IngestionOrchestrator.discover_workflows
    orig_proc = orch_mod.IngestionOrchestrator.process_workflow
    try:
        orch_mod.IngestionOrchestrator.discover_workflows = lambda self, d: [tmp_path]
        orch_mod.IngestionOrchestrator.process_workflow = lambda self, d, write_output=True: fake_rep
        cli_main.cmd_ast_analyze(SimpleNamespace(output_dir=str(tmp_path / "out"), json=True))
    finally:
        orch_mod.IngestionOrchestrator.discover_workflows = orig_disc
        orch_mod.IngestionOrchestrator.process_workflow = orig_proc
    printed = capsys.readouterr().out
    parsed = json.loads(printed)
    assert parsed["total_workflows"] == 1 and parsed["successful_workflows"] == 1
    assert (tmp_path / "out" / "target_mas_ingestion_report.json").exists()


def test_bug10_api_criteria_locking_and_events(tmp_path: Path):
    """Bug 0.10: QualityCriteriaInput legacy drop mapping, thread-safe hydration preserving active runs & selected_dimensions, /events validation, secret scrubbing."""
    from fastapi.testclient import TestClient

    from api.main import create_app
    from api.schemas.experiment import QualityCriteriaInput
    from api.services.artifact_service import ArtifactService
    from api.services.event_service import EventService
    from api.services.experiment_service import ExperimentService

    # 1. Legacy drop fields map cleanly onto min_* / max_regression_vs_foundation
    q_legacy = QualityCriteriaInput(max_faithfulness_drop=0.15, max_context_precision_drop=0.05)
    assert q_legacy.min_faithfulness == 0.65
    assert q_legacy.min_context_precision == 0.75
    assert q_legacy.max_regression_vs_foundation == 0.15

    # Explicit modern fields win over legacy drop fields
    q_modern = QualityCriteriaInput(min_faithfulness=0.82, max_faithfulness_drop=0.20)
    assert q_modern.min_faithfulness == 0.82

    # 2. _hydrate_saved_experiments preserves running runs and restores selected_dimensions
    exp_dir = tmp_path / "reports" / "experiments" / "wf_x" / "exp_saved"
    exp_dir.mkdir(parents=True)
    (exp_dir / "ablation_comparison_report.json").write_text(
        json.dumps({"generated_at": "2026-12-10T00:00:00Z", "num_runs": 2, "executed_dimensions": ["model_selection"]}),
        encoding="utf-8",
    )
    active_dir = tmp_path / "reports" / "experiments" / "wf_x" / "exp_active"
    active_dir.mkdir(parents=True)
    (active_dir / "execution_report.json").write_text(
        json.dumps({"generated_at": "2026-12-10T00:00:00Z", "runs_executed": 1}),
        encoding="utf-8",
    )

    art = ArtifactService(project_root=tmp_path)
    svc = ExperimentService(artifact_service=art, event_service=EventService())
    svc._records["exp_active"] = {
        "experiment_id": "exp_active",
        "workflow_id": "wf_x",
        "experiment_type": "combined_single_workflow",
        "status": "running",
        "created_at": "2026-12-10T01:00:00Z",
        "num_runs": 1,
        "selected_dimensions": ["prompt_optimization"],
    }
    svc._hydrate_saved_experiments()
    assert svc._records["exp_active"]["status"] == "running"
    assert svc._records["exp_saved"]["selected_dimensions"] == ["model_selection"]

    # 3. EventService scrubs gsk_/sk-/Bearer tokens & /events route validates experiment_id
    ev_svc = EventService()
    pub = ev_svc.publish({
        "experiment_id": "exp_1",
        "event_type": "log",
        "payload": {"msg": "auth Bearer eyJhbGciOiJIUzI1NiJ912345 and gsk_FakeSecretToken123456 and sk-or-v1-abc1234567890"},
    })
    msg = pub["payload"]["msg"]
    assert "FakeSecretToken" not in msg
    assert "eyJhbGciOi" not in msg
    assert "sk-or-v1-abc" not in msg
    assert "[REDACTED_SECRET]" in msg

    app = create_app(project_root=tmp_path)
    client = TestClient(app)
    r_bad = client.get("/api/experiments/..bad..id!/events")
    assert r_bad.status_code == 400


