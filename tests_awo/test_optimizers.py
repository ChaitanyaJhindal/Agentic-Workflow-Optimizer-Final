"""
Phase 3 unit tests: All 6 research-grade optimization engines, conflict detection,
Pareto frontier selection, and ROI plan synthesis.
"""

from __future__ import annotations

from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ir.models import (
    AgentNode,
    DataEdge,
    ExecutionTrace,
    ModelConfig,
    PromptTemplate,
    SpanRecord,
    ToolSpec,
    WorkflowGraph,
)
from awo.optimizers import (
    ArtifactStore,
    OptimizationOrchestrator,
    analyze_caching_opportunities,
    analyze_data_handoffs,
    analyze_model_routing,
    analyze_parallelization,
    analyze_prompt_optimization,
    analyze_topology,
    compress_prompt_preserving_invariants,
)


def _sample_graph_and_traces() -> tuple[WorkflowGraph, list[ExecutionTrace]]:
    nodes = [
        AgentNode(
            node_id="extract_invoice",
            label="extract_invoice",
            model=ModelConfig(provider="groq", model_id="openai/gpt-oss-120b"),
            prompt=PromptTemplate(
                system_prompt=(
                    "Date: {today}\n"
                    "Please ensure that you carefully extract JSON fields vendor, amount, currency in order to verify invoice MUST NEVER omit total. "
                    "You are an expert AI assistant designed to extract data thoroughly and accurately.\n"
                    "Extract strictly JSON."
                ),
                static_prefix_chars=5,
                estimated_prompt_tokens=220,
            ),
            output_fields=["vendor", "amount", "raw_blob"],
            source_file="wf.py",
        ),
        AgentNode(
            node_id="fetch_po",
            label="fetch_po",
            model=ModelConfig(provider="groq", model_id="openai/gpt-oss-120b"),
            prompt=PromptTemplate(system_prompt="Lookup purchase order status.", estimated_prompt_tokens=150),
            output_fields=["po_status"],
            pure_computation=True,
            source_file="wf.py",
        ),
        AgentNode(
            node_id="compliance_audit",
            label="compliance_audit",
            model=ModelConfig(provider="groq", model_id="openai/gpt-oss-120b"),
            prompt=PromptTemplate(
                system_prompt="Audit policy compliance. MUST check threshold > 1000 for approval.",
                estimated_prompt_tokens=260,
            ),
            input_fields=["amount", "po_status"],
            output_fields=["approved"],
            is_validation_gate=True,
            source_file="wf.py",
        ),
        AgentNode(
            node_id="rule_threshold",
            label="rule_threshold",
            model=ModelConfig(provider="groq", model_id="openai/gpt-oss-120b"),
            prompt=PromptTemplate(
                system_prompt="If amount > 5000 return escalate else approve using exact arithmetic formula.",
                estimated_prompt_tokens=80,
            ),
            input_fields=["amount"],
            output_fields=["route"],
            source_file="wf.py",
        ),
        AgentNode(
            node_id="step_a",
            label="step_a",
            model=ModelConfig(provider="groq", model_id="openai/gpt-oss-120b"),
            prompt=PromptTemplate(system_prompt="Classify summary category.", estimated_prompt_tokens=300),
            source_file="wf.py",
        ),
        AgentNode(
            node_id="step_b",
            label="step_b",
            model=ModelConfig(provider="groq", model_id="openai/gpt-oss-120b"),
            prompt=PromptTemplate(system_prompt="Format executive bullet.", estimated_prompt_tokens=300),
            source_file="wf.py",
        ),
    ]
    edges = [
        DataEdge(source_node="extract_invoice", target_node="compliance_audit", fields_consumed=["amount"]),
        DataEdge(source_node="fetch_po", target_node="compliance_audit", fields_consumed=["po_status"]),
        DataEdge(source_node="compliance_audit", target_node="rule_threshold", fields_consumed=["amount"]),
        DataEdge(source_node="step_a", target_node="step_b"),
    ]
    graph = WorkflowGraph(workflow_id="ent_inv", name="ent_inv", nodes=nodes, edges=edges)

    traces = []
    big_blob = "X" * 3000
    for i in range(6):
        traces.append(
            ExecutionTrace(
                trace_id=f"tr_{i}",
                workflow_id="ent_inv",
                status="SUCCESS",
                total_latency_ms=3200.0,
                spans=[
                    SpanRecord(
                        span_id=f"s1_{i}",
                        node_id="extract_invoice",
                        model_id="openai/gpt-oss-120b",
                        latency_ms=800.0,
                        prompt_tokens=500,
                        completion_tokens=120,
                        total_tokens=620,
                        cost_usd=0.000147,
                        prompt_text="Extract invoice for vendor ACME amount 1200",
                        output_payload={"vendor": "ACME", "amount": 1200, "raw_blob": big_blob},
                    ),
                    SpanRecord(
                        span_id=f"s2_{i}",
                        node_id="fetch_po",
                        model_id="openai/gpt-oss-120b",
                        latency_ms=700.0,
                        prompt_tokens=300,
                        completion_tokens=60,
                        total_tokens=360,
                        cost_usd=0.000081,
                        output_payload={"po_status": "MATCH"},
                    ),
                    SpanRecord(
                        span_id=f"s3_{i}",
                        node_id="compliance_audit",
                        model_id="openai/gpt-oss-120b",
                        latency_ms=900.0,
                        prompt_tokens=600,
                        completion_tokens=80,
                        total_tokens=680,
                        cost_usd=0.000138,
                    ),
                    SpanRecord(
                        span_id=f"s4_{i}",
                        node_id="rule_threshold",
                        model_id="openai/gpt-oss-120b",
                        latency_ms=300.0,
                        prompt_tokens=150,
                        completion_tokens=20,
                        total_tokens=170,
                        cost_usd=0.0000345,
                        output_payload={"route": "approve"},
                    ),
                    SpanRecord(
                        span_id=f"s5_{i}",
                        node_id="step_a",
                        model_id="openai/gpt-oss-120b",
                        latency_ms=250.0,
                        prompt_tokens=300,
                        completion_tokens=50,
                        total_tokens=350,
                        cost_usd=0.000075,
                    ),
                    SpanRecord(
                        span_id=f"s6_{i}",
                        node_id="step_b",
                        model_id="openai/gpt-oss-120b",
                        latency_ms=250.0,
                        prompt_tokens=300,
                        completion_tokens=50,
                        total_tokens=350,
                        cost_usd=0.000075,
                    ),
                ],
            )
        )
    return graph, traces


def test_individual_six_engines_and_guardrails():
    graph, traces = _sample_graph_and_traces()
    stats = correlate_static_and_runtime(graph, traces)

    # 1. Caching: catches volatile {today} prefix + 5/6 semantic hits on identical prompts
    cache_cands = analyze_caching_opportunities(graph, stats, traces, provider="groq")
    c_ids = {c.candidate_id for c in cache_cands}
    assert "cache_prefix_extract_invoice" in c_ids
    assert "cache_semantic_extract_invoice" in c_ids

    # 2. Model Routing: classifies simple extract_invoice as light Groq model & switches cleanly to OpenRouter catalog
    route_groq = analyze_model_routing(graph, stats, provider="groq")
    assert any(c.target_nodes == ["extract_invoice"] and c.estimated_cost_reduction_pct > 25 for c in route_groq)
    or_graph = graph.model_copy(deep=True)
    for n in or_graph.nodes:
        n.model = ModelConfig(provider="openrouter", model_id="openai/gpt-4o")
    route_or = analyze_model_routing(or_graph, stats, provider="openrouter")
    assert any(
        any(m in str(c.codemod_specs) for m in ("gpt-4o-mini", "gpt-4.1-nano", "gpt-4.1-mini", "gemini-2.5-flash-lite"))
        and c.estimated_cost_reduction_pct > 80
        for c in route_or
    )

    # 3. Parallelization: proposes concurrent execution of wave containing extract_invoice, fetch_po, step_a
    par_cands = analyze_parallelization(graph, stats)
    assert len(par_cands) >= 1 and par_cands[0].estimated_latency_reduction_pct > 15.0

    # Purity barrier blocks co-scheduling two mutating DB writers
    impure_graph = WorkflowGraph(
        workflow_id="impure",
        name="impure",
        nodes=[
            AgentNode(node_id="w1", label="w1", pure_computation=False, tools=[ToolSpec(name="db_write", is_pure=False, side_effects=["write"])]),
            AgentNode(node_id="w2", label="w2", pure_computation=False, tools=[ToolSpec(name="file_write", is_pure=False, side_effects=["write"])]),
        ],
    )
    assert analyze_parallelization(impure_graph, correlate_static_and_runtime(impure_graph, [])) == []

    # 4. Prompt Optimization: compresses verbose filler while preserving MUST/NEVER/JSON & slots
    compressed = compress_prompt_preserving_invariants(
        graph.node_map()["extract_invoice"].prompt.system_prompt,
        required_fields=["vendor", "amount"],
    )
    assert "{today}" in compressed and "MUST NEVER" in compressed
    assert "vendor" in compressed and "amount" in compressed
    assert len(compressed) < len(graph.node_map()["extract_invoice"].prompt.system_prompt)
    prompt_cands = analyze_prompt_optimization(graph, stats)
    assert any(c.target_nodes == ["extract_invoice"] for c in prompt_cands)

    # 5. Topology: proposes rule compile for rule_threshold, DP chain consolidation for (step_a, step_b), never merges compliance_audit
    topo_cands = analyze_topology(graph, stats)
    assert any(c.candidate_id == "topo_rule_rule_threshold" for c in topo_cands)
    assert any(c.evidence.get("subtype") == "dp_chain_consolidation" and set(c.target_nodes) == {"step_a", "step_b"} for c in topo_cands)
    assert not any(
        c.evidence.get("subtype") == "dp_chain_consolidation" and "compliance_audit" in c.target_nodes
        for c in topo_cands
    )

    # 6. Handoff: detects unused vendor/raw_blob on extract_invoice -> compliance_audit AND 3000B blob -> ArtifactStore
    handoff_cands = analyze_data_handoffs(graph, stats, traces, artifact_byte_threshold=2048)
    assert any("vendor" in str(c.evidence.get("pruned_fields")) and "raw_blob" in str(c.evidence.get("pruned_fields")) for c in handoff_cands)
    assert any(c.candidate_id == "handoff_artifact_extract_invoice" for c in handoff_cands)

    store = ArtifactStore()
    ref = store.put({"blob": "abc"})
    assert ref.startswith("artifact://sha256/") and store.get(ref) == {"blob": "abc"}


def test_orchestrator_builds_pareto_plan_with_conflict_detection():
    graph, traces = _sample_graph_and_traces()
    stats = correlate_static_and_runtime(graph, traces)
    plan = OptimizationOrchestrator().build_plan(graph, stats, traces, provider="groq", monthly_run_volume=50_000)

    assert len(plan.candidates) >= 5
    assert len(plan.pareto_candidate_ids) >= 1
    assert len(plan.conflicts) >= 1  # rule_threshold / consolidation overlap flagged cleanly
    assert plan.estimated_total_monthly_savings_usd > 0
    assert set(plan.summary["counts_by_dimension"].keys()) == {
        "caching",
        "model_routing",
        "parallelization",
        "prompt_optimization",
        "topology",
        "data_handoff",
    }
