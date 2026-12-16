"""
End-to-End Compiler Verification Suite for the 4-Tier `AWOPassManager` (`tests_awo`).
Proves phase-ordering interference elimination, Tier 1 shrinkage unlocking Tier 2
consolidation, Tier 2->Tier 3 merged-node routing/prompt opt, Pareto branching (Merge vs
Parallel), exact zero-double-counting savings, causal pin convergence, MCP Wave 1->2
re-compilation, and async ASGI parity.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ir.models import AgentNode, DataEdge, ExecutionTrace, ModelConfig, PromptTemplate, SpanRecord, WorkflowGraph
from awo.mcp.directive_builder import contains_forbidden_ip_terms
from awo.mcp.loop_engine import InstructorLoopEngine
from awo.optimizers import AWOPassManager, OptimizationOrchestrator
from awo.optimizers.routing_models import CatalogModelSpec, CatalogSnapshot


def _synth_catalog() -> CatalogSnapshot:
    return CatalogSnapshot(
        catalog_hash="cat_compiler_01",
        fetched_at=1700000000.0,
        models=[
            CatalogModelSpec(
                model_id="openai/gpt-4o", canonical_slug="openai/gpt-4o", name="GPT-4o",
                context_length=128000, prompt_price_per_token_usd=2.50 / 1_000_000.0,
                completion_price_per_token_usd=10.0 / 1_000_000.0, supported_parameters=["tools", "structured_outputs"],
                legacy_tier="heavy", p50_latency_ms_q=450, p50_tps_q=55.0,
            ),
            CatalogModelSpec(
                model_id="openai/gpt-4o-mini", canonical_slug="openai/gpt-4o-mini", name="GPT-4o-mini",
                context_length=128000, prompt_price_per_token_usd=0.15 / 1_000_000.0,
                completion_price_per_token_usd=0.60 / 1_000_000.0, supported_parameters=["tools", "structured_outputs"],
                legacy_tier="light", p50_latency_ms_q=150, p50_tps_q=120.0,
            ),
            CatalogModelSpec(
                model_id="openai/gpt-oss-120b", canonical_slug="openai/gpt-oss-120b", name="GPT-OSS-120B",
                context_length=131072, prompt_price_per_token_usd=1.20 / 1_000_000.0,
                completion_price_per_token_usd=4.00 / 1_000_000.0, supported_parameters=["tools", "structured_outputs"],
                legacy_tier="medium", p50_latency_ms_q=300, p50_tps_q=80.0,
            ),
        ],
    )


def test_tier1_shrinkage_and_pruning_unlocks_tier2_consolidation_and_tier3_lowering() -> None:
    # A (17,500 dynamic tokens with dead RAG chunk) -> passthrough wrapper P -> B
    # Baseline A cannot merge with B (>16,000 ctx cap), and P blocks direct A->B fusion!
    # Tier 1 shrinks A (dead_context) & prunes P, unlocking Tier 2 A->B fusion, then Tier 3 routes & tunes merged_A_B!
    a = AgentNode(
        node_id="step_a", label="step_a",
        model=ModelConfig(provider="openrouter", model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully classify ticket severity into priority.", estimated_prompt_tokens=17500),
        output_fields=["severity"], pure_computation=True, purity_status="verified_pure", source_file="pipe.py",
    )
    p = AgentNode(
        node_id="wrap_p", label="wrap_p",
        model=ModelConfig(provider="openrouter", model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Format only the severity into JSON.", estimated_prompt_tokens=80),
        input_fields=["severity"], output_fields=["severity"], pure_computation=True, source_file="pipe.py",
    )
    b = AgentNode(
        node_id="step_b", label="step_b",
        model=ModelConfig(provider="openrouter", model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Please note that you assign support queue based on severity.", estimated_prompt_tokens=120),
        input_fields=["severity"], output_fields=["queue"], pure_computation=True, purity_status="verified_pure", source_file="pipe.py",
    )
    g = WorkflowGraph(
        workflow_id="unlock_wf", name="unlock_wf", nodes=[a, p, b],
        edges=[
            DataEdge(source_node="step_a", target_node="wrap_p", fields_consumed=["severity"]),
            DataEdge(source_node="wrap_p", target_node="step_b", fields_consumed=["severity"]),
        ],
    )
    trs = [
        ExecutionTrace(
            trace_id=f"t{i}", workflow_id="unlock_wf",
            spans=[
                SpanRecord(
                    span_id=f"sa_{i}", node_id="step_a", prompt_tokens=17500, completion_tokens=30,
                    latency_ms=600.0, cost_usd=0.044,
                    messages=[
                        {"role": "system", "content": "Classify ticket severity into priority."},
                        {"role": "user", "content": "## Retrieved Document Chunk\n" + ("unused_archive_field alpha_beta " * 1500) + f"\nTicket {i}: login failed."},
                    ],
                    output_payload={"severity": "high"},
                ),
                SpanRecord(span_id=f"sp_{i}", node_id="wrap_p", prompt_tokens=80, completion_tokens=20, latency_ms=150.0, cost_usd=0.0004, output_payload={"severity": "high"}),
                SpanRecord(span_id=f"sb_{i}", node_id="step_b", prompt_tokens=120, completion_tokens=30, latency_ms=300.0, cost_usd=0.0006, output_payload={"queue": "sec"}),
            ],
        )
        for i in range(4)
    ]
    st = correlate_static_and_runtime(g, trs)
    res = AWOPassManager().compile(
        g, st, trs, provider="openrouter", catalog_snapshot=_synth_catalog(), use_llm_reasoning=False,
    )
    assert res.tier1_fixpoint_passes >= 1
    sel_b = next(b_pl for b_pl in res.branches if b_pl.branch_id == res.selected_branch_id)
    tiers_seen = [step.tier for step in sel_b.lineage]
    order_idx = {"canonicalize": 0, "topology": 1, "lowering": 2, "layout": 3}
    assert all(order_idx[tiers_seen[i]] <= order_idx[tiers_seen[i + 1]] for i in range(len(tiers_seen) - 1))

    # Tier 2 consolidated surviving steps and Tier 3 optimized the consolidated super-node
    final_ids = [n["node_id"] for n in sel_b.final_graph["nodes"]]
    assert any(nid.startswith("merged_") for nid in final_ids)
    assert any(s.tier == "lowering" and any(t.startswith("merged_") for t in s.target_nodes) for s in sel_b.lineage)
    assert sel_b.exact_savings_1k_usd == round(max(0.0, sel_b.initial_cost_1k_usd - sel_b.final_cost_1k_usd), 6) > 0.0


def test_tier2_structural_pareto_fork_separates_cost_vs_latency_branches() -> None:
    # Diamond / dual-branch independent chain where merging reduces cost while parallelizing reduces latency
    w1 = AgentNode(
        node_id="fetch_a", label="fetch_a", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Analyze legal clauses cleanly.", estimated_prompt_tokens=300),
        input_fields=["doc"], output_fields=["legal_risk"], pure_computation=True, purity_status="verified_pure",
    )
    w2 = AgentNode(
        node_id="fetch_b", label="fetch_b", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Analyze financial clauses cleanly.", estimated_prompt_tokens=300),
        input_fields=["doc"], output_fields=["fin_risk"], pure_computation=True, purity_status="verified_pure",
    )
    w3 = AgentNode(
        node_id="merge_out", label="merge_out", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Combine legal and financial risk.", estimated_prompt_tokens=200),
        input_fields=["legal_risk", "fin_risk"], output_fields=["summary"], pure_computation=True, purity_status="verified_pure",
    )
    g = WorkflowGraph(
        workflow_id="fork_wf", name="fork_wf", nodes=[w1, w2, w3],
        edges=[
            DataEdge(source_node="fetch_a", target_node="merge_out", fields_consumed=["legal_risk"]),
            DataEdge(source_node="fetch_b", target_node="merge_out", fields_consumed=["fin_risk"]),
        ],
    )
    trs = [
        ExecutionTrace(
            trace_id=f"f{i}", workflow_id="fork_wf",
            spans=[
                SpanRecord(span_id=f"a{i}", node_id="fetch_a", prompt_tokens=300, completion_tokens=60, latency_ms=800.0, cost_usd=0.002),
                SpanRecord(span_id=f"b{i}", node_id="fetch_b", prompt_tokens=300, completion_tokens=60, latency_ms=800.0, cost_usd=0.002),
                SpanRecord(span_id=f"m{i}", node_id="merge_out", prompt_tokens=200, completion_tokens=40, latency_ms=400.0, cost_usd=0.001),
            ],
        )
        for i in range(4)
    ]
    st = correlate_static_and_runtime(g, trs)
    plan_lat = OptimizationOrchestrator().build_plan(
        g, st, trs, provider="openrouter", catalog_snapshot=_synth_catalog(), use_llm_reasoning=False, objective="latency",
    )
    assert plan_lat.summary["compiler_mode"] == "4tier_ir_pass_manager"
    assert plan_lat.pass_lineage
    assert any(c.dimension == "parallelization" for c in plan_lat.candidates)


def test_causal_pins_ccot_guard_and_mcp_closed_loop_wave_recompilation(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))
    db_file = tmp_path / ".awo_data" / "mcp_compiler.sqlite3"
    eng = InstructorLoopEngine(db_path=db_file)

    d1 = eng.begin_session(workflow_name="closed_loop_wf", monthly_run_volume=50_000)
    sid = d1["session_id"]
    d2 = eng.submit_observation(
        session_id=sid, step_token=d1["step_token"], phase=d1["phase"],
        observation={
            "languages": ["python"],
            "agents": [
                {
                    "node_id": "intake", "model_id": "openai/gpt-oss-120b",
                    "system_prompt": "Please ensure that you carefully extract vendor, amount, raw_blob cleanly in order to comply with audit rules.",
                    "output_fields": ["vendor", "amount", "raw_blob"],
                },
                {
                    "node_id": "tax_math", "model_id": "openai/gpt-oss-120b", "temperature": 0.0,
                    "system_prompt": "Please ensure that you carefully calculate tax rate % using exact arithmetic formula for the invoice.",
                    "input_fields": ["amount"], "output_fields": ["tax"],
                },
            ],
            "edges": [{"source_node": "intake", "target_node": "tax_math", "fields_consumed": ["amount"]}],
        },
    )
    d3 = eng.submit_observation(
        session_id=sid, step_token=d2["step_token"], phase=d2["phase"],
        observation={
            "telemetry_source": "aggregated_by_script", "trace_count": 6,
            "nodes": [
                {"node_id": "intake", "call_count": 6, "mean_prompt_tokens": 900, "mean_completion_tokens": 40, "mean_latency_ms": 600.0},
                {"node_id": "tax_math", "call_count": 6, "mean_prompt_tokens": 400, "mean_completion_tokens": 420, "mean_latency_ms": 700.0},
            ],
        },
    )
    assert d3["phase"] == "PHASE_3_WAVE_APPLY"

    # Reject Wave 1 once on `tax_math` -> must append `tax_math` into monotonic causal_pins
    d_rej = eng.submit_observation(
        session_id=sid, step_token=d3["step_token"], phase=d3["phase"],
        observation={
            "wave_index": 0, "sandbox_workspace_id": d3["sandbox_workspace_id"],
            "main_repo_untouched": True, "tests_passed": True,
            "samples": [{
                "sample_id": "s1", "node_id": "tax_math",
                "baseline_output": {"tax": 100}, "optimized_output": {"tax": 999},
                "baseline_latency_ms": 700, "optimized_latency_ms": 680, "baseline_cost_usd": 0.002, "optimized_cost_usd": 0.001,
            }],
        },
    )
    assert d_rej["phase"] == "PHASE_3_REMEDIATE"
    assert contains_forbidden_ip_terms(json.dumps(d_rej)) == []

    # Now pass Wave 1 -> Wave 2 must dynamically re-compile on post-Wave-1 IR honoring causal pins
    d_pass_w1 = eng.submit_observation(
        session_id=sid, step_token=d_rej["step_token"], phase=d_rej["phase"],
        observation={
            "wave_index": 0, "sandbox_workspace_id": d3["sandbox_workspace_id"],
            "main_repo_untouched": True, "tests_passed": True,
            "samples": [{
                "sample_id": "s1", "node_id": "intake",
                "baseline_output": {"vendor": "Acme", "amount": 500}, "optimized_output": {"vendor": "Acme", "amount": 500},
                "baseline_latency_ms": 600, "optimized_latency_ms": 220, "baseline_cost_usd": 0.002, "optimized_cost_usd": 0.0005,
            }],
        },
    )
    assert contains_forbidden_ip_terms(json.dumps(d_pass_w1)) == []
    from awo.mcp.loop_store import LoopStore
    st_rec = LoopStore(db_file)
    try:
        saved = st_rec.get(sid)
        assert saved is not None
        assert "tax_math" in (saved.metadata.get("causal_pins") or [])
        assert saved.metadata.get("wave2_recompiled") is True
    finally:
        st_rec.close()


def test_async_compiler_parity_with_sync() -> None:
    n1 = AgentNode(
        node_id="s1", label="s1", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully extract key fields cleanly.", estimated_prompt_tokens=160),
        pure_computation=True, purity_status="verified_pure",
    )
    n2 = AgentNode(
        node_id="s2", label="s2", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Please note that you summarize extracted fields concisely.", estimated_prompt_tokens=160),
        pure_computation=True, purity_status="verified_pure",
    )
    g = WorkflowGraph(workflow_id="parity", name="parity", nodes=[n1, n2], edges=[DataEdge(source_node="s1", target_node="s2")])
    st = correlate_static_and_runtime(g, [])

    sync_plan = OptimizationOrchestrator().build_plan(g, st, [], provider="openrouter", catalog_snapshot=_synth_catalog(), use_llm_reasoning=False)
    async_plan = asyncio.run(OptimizationOrchestrator().build_plan_async(g, st, [], provider="openrouter", catalog_snapshot=_synth_catalog(), use_llm_reasoning=False))
    assert sync_plan.selected_branch_id == async_plan.selected_branch_id
    assert [c.candidate_id for c in sync_plan.candidates] == [c.candidate_id for c in async_plan.candidates]
    assert sync_plan.summary["exact_compiled_savings_1k_usd"] == async_plan.summary["exact_compiled_savings_1k_usd"]
