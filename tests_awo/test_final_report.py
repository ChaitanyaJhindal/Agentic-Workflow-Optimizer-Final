"""
Tests for the customer-facing Final Optimization Report (`awo/reports/final_report.py`
and `dynamic_workplace_service.py`), verifying Before-vs-After metrics, per-engine
attribution, measured verification enrichment, and zero internal IP/jargon leakage.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from awo.mcp.directive_builder import contains_forbidden_ip_terms
from awo.reports.final_report import build_final_optimization_report, enrich_verification_with_pairs
from awo.sandbox.shadow_runner import ShadowSamplePair

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TMAS_ROOT = _REPO_ROOT / "Target-MAS-Dataset-main"

_INTERNAL_JARGON = ("ragas", "pareto", "bellman", "bernstein", "tfidf", "tf-idf", "sqlite", "libcst", "4-tier", "jev")


def test_final_report_before_after_engines_and_ip_hiding() -> None:
    pairs = [
        ShadowSamplePair(
            sample_id="s1",
            node_id="intake",
            baseline_output={"decision": "APPROVE", "amount": 500},
            optimized_output={"decision": "APPROVE", "amount": 500},
            baseline_tokens=1600,
            optimized_tokens=800,
            baseline_latency_ms=1800.0,
            optimized_latency_ms=900.0,
            baseline_cost_usd=0.0040,
            optimized_cost_usd=0.0016,
        ),
        ShadowSamplePair(
            sample_id="s2",
            node_id="approver",
            baseline_output={"decision": "REJECT", "amount": 9000},
            optimized_output={"decision": "REJECT", "amount": 9000},
            baseline_tokens=1400,
            optimized_tokens=700,
            baseline_latency_ms=1200.0,
            optimized_latency_ms=700.0,
            baseline_cost_usd=0.0030,
            optimized_cost_usd=0.0014,
        ),
    ]
    ver = enrich_verification_with_pairs(
        {"passed": True, "sample_count": 2, "tier1_decision_flips": 0, "failures": []},
        pairs,
    )
    candidates = [
        {
            "candidate_id": "c_model",
            "raw_dimension": "model_routing",
            "dimension": "model_selection",
            "target_agents": ["intake"],
            "title": "Route intake extractor to lighter tier via Pareto frontier and RAGAS",
            "estimated_cost_reduction_pct": 60.0,
            "estimated_token_reduction_pct": 0.0,
            "estimated_latency_reduction_pct": 40.0,
            "estimated_savings_usd_per_1k_runs": 2.40,
            "recommended_model": "openai/gpt-oss-20b",
            "supporting_evidence": {"current_model": "openai/gpt-oss-120b", "proposed_candidate_models": ["openai/gpt-oss-20b"]},
            "risk_level": "low",
        },
        {
            "candidate_id": "c_bloat",
            "raw_dimension": "context_bloat",
            "dimension": "context_bloat",
            "target_agents": ["intake", "approver"],
            "title": "Strip unused schemas and LibCST redundant prompt rules",
            "estimated_cost_reduction_pct": 30.0,
            "estimated_token_reduction_pct": 50.0,
            "estimated_latency_reduction_pct": 25.0,
            "estimated_savings_usd_per_1k_runs": 1.60,
            "risk_level": "low",
        },
    ]

    rep = build_final_optimization_report(
        workflow_name="claims_flow",
        agents=[{"agent_id": "intake"}, {"agent_id": "approver"}],
        candidates=candidates,
        diffs=[{"file_path": "claims.py", "modified": True}],
        verification=ver,
        baseline_metrics={"mean_latency_seconds": 3.0, "mean_tokens": 3000, "mean_cost_usd": 0.007},
        monthly_run_volume=100_000,
        trace_count=20,
    )

    assert rep["data_basis"] == "verified_measured"
    assert rep["verification"]["status"] == "passed"
    assert rep["headline"]["engines_applied_count"] == 2
    assert rep["headline"]["monthly_savings_usd"] == 400.0
    assert len(rep["before_after"]) == 5

    eng_names = [e["engine_name"] for e in rep["engines"]]
    assert eng_names == ["Model Routing Engine", "Context & Memory Engine"]
    assert rep["engines"][0]["monthly_savings_usd"] == 240.0
    assert rep["engines"][0]["share_of_savings_pct"] == 60.0
    assert "openai/gpt-oss-120b" in rep["engines"][0]["before_summary"]
    assert "openai/gpt-oss-20b" in rep["engines"][0]["after_summary"]

    blob = json.dumps(rep).lower()
    assert contains_forbidden_ip_terms(blob) == []
    for bad in _INTERNAL_JARGON:
        assert bad not in blob, f"Internal jargon leaked into final report: {bad}"


def test_dynamic_workplace_bundle_attaches_clean_final_report() -> None:
    if str(_TMAS_ROOT) not in sys.path:
        sys.path.insert(0, str(_TMAS_ROOT))
    from api.services.dynamic_workplace_service import build_dynamic_workplace_bundle

    session = {
        "session_id": "sess_rep_1",
        "workflow_id": "invoice_flow",
        "workflow_name": "invoice_flow",
        "source": "mcp_agent",
        "provider": "openrouter",
        "updated_at": 1700000000.0,
        "graph": {
            "nodes": [
                {"node_id": "extractor", "label": "Extractor", "model": {"model_id": "openai/gpt-oss-120b"}},
                {"node_id": "reviewer", "label": "Reviewer", "model": {"model_id": "openai/gpt-oss-120b"}},
            ],
            "edges": [{"source_node": "extractor", "target_node": "reviewer"}],
        },
        "stats": {"trace_count": 12, "mean_latency_ms": 2200.0, "mean_tokens": 2000.0, "mean_cost_usd": 0.005},
        "plan": {
            "estimated_total_monthly_savings_usd": 250.0,
            "summary": {"monthly_run_volume": 100_000},
            "candidates": [
                {
                    "candidate_id": "c1",
                    "dimension": "caching",
                    "target_nodes": ["extractor"],
                    "title": "Enable static prefix caching",
                    "estimated_cost_reduction_pct": 35.0,
                    "estimated_token_reduction_pct": 30.0,
                    "estimated_latency_reduction_pct": 20.0,
                    "estimated_savings_usd_per_1k_runs": 2.5,
                    "risk_level": "low",
                }
            ],
        },
        "verification": {"passed": True, "sample_count": 10, "tier1_decision_flips": 0},
        "diffs": [{"file_path": "invoice.py", "modified": True, "unified_diff": "+cache"}],
    }
    bundle = build_dynamic_workplace_bundle(session)
    fr = bundle["report_bundle"]["final_report"]
    assert fr["workflow_name"] == "invoice_flow"
    assert fr["engines"][0]["engine_name"] == "Response & Prefix Caching Engine"
    assert "# Final Optimization Report — invoice_flow" in bundle["report_bundle"]["markdown_report"]
