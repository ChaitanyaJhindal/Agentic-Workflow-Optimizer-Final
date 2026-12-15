"""Comprehensive Stage 3 verification suite for upgraded Engine 3 (Arch 6 Universal Parallelization)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path

from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.ingestion import (
    PolyglotCodeAnalyzer,
    correlate_static_and_runtime,
    import_legacy_traces,
    ingest_traces,
    synthesize_graph_from_traces,
)
from awo.integrations.github_app.pr_linter import PRLinter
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
from awo.mcp.context_probes import CONTEXT_FORENSIC_PROBE_SNIPPET
from awo.mcp.directive_builder import contains_forbidden_ip_terms, translate_candidate_to_directive
from awo.optimizers import OptimizationOrchestrator, analyze_parallelization, analyze_parallelization_async
from awo.providers.base import LLMRequest, LLMResponse, UsageMetrics


class _MockParallelProvider:
    provider_name = "openrouter"

    def __init__(self) -> None:
        self.jev_calls = 0
        self.complete_calls = 0
        self.cards: list[str] = []

    async def call_jev(self, state, questions, **kwargs):
        self.jev_calls += 1
        card = json.dumps(state)
        self.cards.append(card)
        assert len(card) <= 2400
        qname = next(iter(questions.keys()))
        return {"answers": {qname: {"probabilities": {"true": 0.90}, "confidence": 0.90}}}

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.complete_calls += 1
        self.cards.append(str(request.messages[-1]["content"]))
        assert len(self.cards[-1]) <= 2400
        return LLMResponse(
            content=json.dumps({"possible_conflict": False, "note": "Verified disjoint read helpers"}),
            model="openai/gpt-oss-20b",
            provider="openrouter",
            usage=UsageMetrics(prompt_tokens=60, completion_tokens=20, total_tokens=80),
        )


def test_archetype_1_acyclic_fanout_cpm_speedup() -> None:
    graph = WorkflowGraph(
        workflow_id="arch1_fanout",
        name="arch1_fanout",
        nodes=[
            AgentNode(node_id="intake", label="intake", purity_status="verified_pure", output_fields=["doc"]),
            AgentNode(node_id="branch_a", label="branch_a", purity_status="verified_pure", input_fields=["doc"], output_fields=["a_out"]),
            AgentNode(node_id="branch_b", label="branch_b", purity_status="verified_pure", input_fields=["doc"], output_fields=["b_out"]),
            AgentNode(node_id="synth", label="synth", purity_status="verified_pure", input_fields=["a_out", "b_out"]),
        ],
        edges=[
            DataEdge(source_node="intake", target_node="branch_a", edge_kind="data_flow", fields_consumed=["doc"]),
            DataEdge(source_node="intake", target_node="branch_b", edge_kind="data_flow", fields_consumed=["doc"]),
            DataEdge(source_node="branch_a", target_node="synth", edge_kind="data_flow", fields_consumed=["a_out"]),
            DataEdge(source_node="branch_b", target_node="synth", edge_kind="data_flow", fields_consumed=["b_out"]),
        ],
    )
    traces = [
        ExecutionTrace(
            trace_id="t1",
            workflow_id="arch1_fanout",
            spans=[
                SpanRecord(span_id="s1", node_id="intake", latency_ms=200.0),
                SpanRecord(span_id="s2", node_id="branch_a", latency_ms=900.0),
                SpanRecord(span_id="s3", node_id="branch_b", latency_ms=800.0),
                SpanRecord(span_id="s4", node_id="synth", latency_ms=400.0),
            ],
        )
    ]
    stats = correlate_static_and_runtime(graph, traces)
    cands = analyze_parallelization(graph, stats, traces)
    waves = [c for c in cands if c.candidate_id.startswith("parallel_wave_")]
    assert len(waves) == 1
    assert set(waves[0].target_nodes) == {"branch_a", "branch_b"}
    assert waves[0].evidence["purity_verified"] is True
    assert waves[0].requires_shadow_validation is False
    assert waves[0].estimated_latency_reduction_pct >= 25.0


def test_archetype_2_cyclic_langgraph_tarjan_scc() -> None:
    graph = WorkflowGraph(
        workflow_id="arch2_cyclic",
        name="arch2_cyclic",
        nodes=[
            AgentNode(node_id="planner", label="planner", framework="langgraph", purity_status="verified_pure", output_fields=["plan"]),
            AgentNode(node_id="tool_a", label="tool_a", framework="langgraph", purity_status="verified_pure", input_fields=["plan"], output_fields=["a_res"], write_fields=["a_res"]),
            AgentNode(node_id="tool_b", label="tool_b", framework="langgraph", purity_status="verified_pure", input_fields=["plan"], output_fields=["b_res"], write_fields=["b_res"]),
            AgentNode(node_id="validator", label="validator", framework="langgraph", purity_status="verified_pure", input_fields=["a_res", "b_res"], output_fields=["valid"]),
            AgentNode(node_id="finalize", label="finalize", framework="langgraph", purity_status="verified_pure", input_fields=["valid"]),
        ],
        edges=[
            DataEdge(source_node="planner", target_node="tool_a", edge_kind="data_flow", fields_consumed=["plan"]),
            DataEdge(source_node="planner", target_node="tool_b", edge_kind="data_flow", fields_consumed=["plan"]),
            DataEdge(source_node="tool_a", target_node="tool_b", edge_kind="control_flow", conditional=False),
            DataEdge(source_node="tool_a", target_node="validator", edge_kind="data_flow", fields_consumed=["a_res"]),
            DataEdge(source_node="tool_b", target_node="validator", edge_kind="data_flow", fields_consumed=["b_res"]),
            DataEdge(source_node="validator", target_node="planner", edge_kind="control_flow", conditional=True),
            DataEdge(source_node="validator", target_node="finalize", edge_kind="data_flow", fields_consumed=["valid"]),
        ],
    )
    traces = [
        ExecutionTrace(
            trace_id="tc1",
            workflow_id="arch2_cyclic",
            spans=[
                SpanRecord(span_id="1", node_id="planner", latency_ms=200.0),
                SpanRecord(span_id="2", node_id="tool_a", latency_ms=700.0),
                SpanRecord(span_id="3", node_id="tool_b", latency_ms=650.0),
                SpanRecord(span_id="4", node_id="validator", latency_ms=200.0),
                SpanRecord(span_id="5", node_id="finalize", latency_ms=300.0),
            ],
        )
    ]
    stats = correlate_static_and_runtime(graph, traces)
    cands, diag = analyze_parallelization(graph, stats, traces, return_diagnostics=True)
    assert diag.cyclic_sccs and set(diag.cyclic_sccs[0]) == {"planner", "tool_a", "tool_b", "validator"}
    waves = [c for c in cands if c.candidate_id.startswith("parallel_wave_")]
    assert any(set(w.target_nodes) == {"tool_a", "tool_b"} and w.evidence["inside_cyclic_scc"] for w in waves)
    assert all(w.requires_shadow_validation is True for w in waves if set(w.target_nodes) == {"tool_a", "tool_b"})


def test_archetype_3_sequential_chains_observed_and_unconditional_control_flow(tmp_path: Path) -> None:
    # 3a. Trace-only sequential rows without parent_span_id -> observed_execution_order
    raw_rows = [
        {"trace_id": "tr1", "node_id": "step_x", "start_offset_ms": 0, "end_offset_ms": 600, "latency_ms": 600},
        {"trace_id": "tr1", "node_id": "step_y", "start_offset_ms": 600, "end_offset_ms": 1200, "latency_ms": 600},
        {"trace_id": "tr1", "node_id": "step_z", "start_offset_ms": 1200, "end_offset_ms": 1800, "latency_ms": 600},
    ]
    traces = ingest_traces(raw_rows, workflow_id="trace_seq")
    syn_graph = synthesize_graph_from_traces(traces, workflow_id="trace_seq")
    assert all(e.edge_kind == "observed_execution_order" for e in syn_graph.edges)
    assert all(n.purity_status == "unknown_opaque" for n in syn_graph.nodes)
    syn_stats = correlate_static_and_runtime(syn_graph, traces)
    cands_3a = analyze_parallelization(syn_graph, syn_stats, traces)
    assert any(set(c.target_nodes) == {"step_x", "step_y", "step_z"} and c.requires_shadow_validation is True for c in cands_3a)

    # 3b. Google ADK SequentialAgent unconditional control_flow chain (Fix 1)
    adk_file = tmp_path / "adk_seq.py"
    adk_file.write_text(
        """from google.adk.agents import LlmAgent, SequentialAgent

agent_a = LlmAgent(name="agent_a", model="gemini-2.5-flash", instruction="Classify intent")
agent_b = LlmAgent(name="agent_b", model="gemini-2.5-flash", instruction="Check SLA")
agent_c = LlmAgent(name="agent_c", model="gemini-2.5-flash", instruction="Fetch locale")
root = SequentialAgent(name="pipe", sub_agents=[agent_a, agent_b, agent_c])
""",
        encoding="utf-8",
    )
    adk_graph = PolyglotCodeAnalyzer().analyze_path(adk_file, workflow_id="adk_seq")
    for nid, inp, outp in (("agent_a", ["q"], ["intent"]), ("agent_b", ["q"], ["sla"]), ("agent_c", ["q"], ["locale"])):
        n = adk_graph.node_map()[nid]
        n.input_fields = inp
        n.output_fields = outp
    assert any(e.edge_kind == "control_flow" and not e.conditional for e in adk_graph.edges)
    adk_stats = correlate_static_and_runtime(adk_graph, [])
    cands_3b, diag_3b = analyze_parallelization(adk_graph, adk_stats, [], return_diagnostics=True)
    assert "agent_a->agent_b" in diag_3b.relaxed_control_edges
    assert any(set(c.target_nodes) == {"agent_a", "agent_b", "agent_c"} and c.estimated_latency_reduction_pct >= 60.0 for c in cands_3b)


def test_archetype_4_already_parallel_timestamp_overlap_suppressed() -> None:
    graph = WorkflowGraph(
        workflow_id="arch4_overlap",
        name="arch4_overlap",
        nodes=[
            AgentNode(node_id="worker_1", label="worker_1", purity_status="verified_pure"),
            AgentNode(node_id="worker_2", label="worker_2", purity_status="verified_pure"),
        ],
    )
    # Proxy / OTel overlapping intervals (both running concurrently [1000..2000ms] & [1050..1950ms])
    proxy_traces = ingest_traces([
        {"trace_id": "p1", "node_id": "worker_1", "started_at": "2026-12-01T10:00:01Z", "ended_at": "2026-12-01T10:00:02Z", "latency_ms": 1000},
        {"trace_id": "p1", "node_id": "worker_2", "started_at": "2026-12-01T10:00:01.050000Z", "ended_at": "2026-12-01T10:00:01.950000Z", "latency_ms": 900},
    ], workflow_id="arch4_overlap")
    assert proxy_traces[0].spans[0].start_time_ns > 0
    stats = correlate_static_and_runtime(graph, proxy_traces)
    cands, diag = analyze_parallelization(graph, stats, proxy_traces, return_diagnostics=True)
    assert cands == []
    assert diag.overlap_suppressed_waves == [["worker_1", "worker_2"]]


def test_archetype_5_ts_polyglot_and_unknown_opaque_guard(tmp_path: Path) -> None:
    (tmp_path / "flow.ts").write_text(
        """import { generateText } from 'ai';
export async function handle(q: string) {
  const a = await generateText({ model: 'gpt-4o-mini', system: 'Extract tags', prompt: q });
  const b = await generateText({ model: 'gpt-4o-mini', system: 'Score urgency', prompt: q });
  const c = await axios.post('https://api.openai.com/v1/chat/completions', { model: 'gpt-4o-mini', system: 'Persist log', prompt: q });
  return { a, b, c };
}
""",
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(tmp_path, workflow_id="arch5_ts")
    nmap = graph.node_map()
    assert nmap["a"].purity_status == "unknown_opaque"
    assert nmap["b"].purity_status == "unknown_opaque"
    assert nmap["c"].purity_status == "known_impure"
    stats = correlate_static_and_runtime(graph, [])
    cands = analyze_parallelization(graph, stats, [])
    wave_cands = [c for c in cands if c.candidate_id.startswith("parallel_wave_")]
    assert wave_cands
    assert wave_cands[0].requires_shadow_validation is True
    assert wave_cands[0].risk_level == "medium"
    assert wave_cands[0].evidence["purity_verified"] is False


def test_archetype_6_shared_state_waw_war_vs_plain_python_locals(tmp_path: Path) -> None:
    # 6a. Plain Python independent functions returning generic {"result": ...} -> NOT WAW blocked (Fix 2)
    (tmp_path / "plain.py").write_text(
        """from openai import OpenAI
client = OpenAI()

def check_credit(cust_id):
    client.chat.completions.create(model="gpt-4o", messages=[{"role":"system","content":"Credit"}])
    return {"result": True}

def check_inventory(sku_id):
    client.chat.completions.create(model="gpt-4o", messages=[{"role":"system","content":"Stock"}])
    return {"result": "in_stock"}
""",
        encoding="utf-8",
    )
    plain_g = PolyglotCodeAnalyzer().analyze_path(tmp_path / "plain.py", workflow_id="plain_locals")
    assert not (plain_g.node_map()["check_credit"].metadata["parallel_forensics"]["has_shared_state"])
    plain_cands = analyze_parallelization(plain_g, correlate_static_and_runtime(plain_g, []))
    assert any(set(c.target_nodes) == {"check_credit", "check_inventory"} for c in plain_cands)

    # 6b. Shared LangGraph state mutations WAW-blocked without reducer, unlocked with Annotated[..., operator.add]
    unreduced = WorkflowGraph(
        workflow_id="lg_waw",
        name="lg_waw",
        nodes=[
            AgentNode(node_id="w1", label="w1", framework="langgraph", purity_status="verified_pure", output_fields=["summary"]),
            AgentNode(node_id="w2", label="w2", framework="langgraph", purity_status="verified_pure", output_fields=["summary"]),
        ],
    )
    c_blocked, diag_blocked = analyze_parallelization(unreduced, correlate_static_and_runtime(unreduced, []), return_diagnostics=True)
    assert c_blocked == [] and any(c.conflict_kind == "WAW" for c in diag_blocked.bernstein_conflicts)

    reduced = unreduced.model_copy(deep=True)
    for n in reduced.nodes:
        n.state_reducers = {"summary": "operator.add"}
    c_ok = analyze_parallelization(reduced, correlate_static_and_runtime(reduced, []))
    assert any(set(c.target_nodes) == {"w1", "w2"} for c in c_ok)


def test_archetype_7_off_critical_path_rejected() -> None:
    graph = WorkflowGraph(
        workflow_id="arch7_off_cpm",
        name="arch7_off_cpm",
        nodes=[
            AgentNode(node_id="root", label="root", purity_status="verified_pure", input_fields=["x"], output_fields=["x"]),
            AgentNode(node_id="heavy", label="heavy", purity_status="verified_pure", input_fields=["x"], output_fields=["h"]),
            AgentNode(node_id="small_a", label="small_a", purity_status="verified_pure", input_fields=["x"], output_fields=["a"]),
            AgentNode(node_id="small_b", label="small_b", purity_status="verified_pure", input_fields=["x"], output_fields=["b"]),
            AgentNode(node_id="sink", label="sink", purity_status="verified_pure", input_fields=["h", "a", "b"]),
        ],
        edges=[
            DataEdge(source_node="root", target_node="heavy", edge_kind="parallel_branch", fields_consumed=["x"]),
            DataEdge(source_node="root", target_node="small_a", edge_kind="data_flow", fields_consumed=["x"]),
            DataEdge(source_node="small_a", target_node="small_b", edge_kind="observed_execution_order"),
            DataEdge(source_node="heavy", target_node="sink", edge_kind="data_flow", fields_consumed=["h"]),
            DataEdge(source_node="small_a", target_node="sink", edge_kind="data_flow", fields_consumed=["a"]),
            DataEdge(source_node="small_b", target_node="sink", edge_kind="data_flow", fields_consumed=["b"]),
        ],
    )
    traces = [
        ExecutionTrace(
            trace_id="toff1",
            workflow_id="arch7_off_cpm",
            spans=[
                SpanRecord(span_id="1", node_id="root", latency_ms=100.0),
                SpanRecord(span_id="2", node_id="heavy", latency_ms=5000.0),
                SpanRecord(span_id="3", node_id="small_a", latency_ms=180.0),
                SpanRecord(span_id="4", node_id="small_b", latency_ms=180.0),
                SpanRecord(span_id="5", node_id="sink", latency_ms=100.0),
            ],
        )
    ]
    cands, diag = analyze_parallelization(graph, correlate_static_and_runtime(graph, traces), traces, return_diagnostics=True)
    assert not any(set(c.target_nodes) == {"small_a", "small_b"} for c in cands)
    assert ["small_a", "small_b"] in diag.off_critical_path_rejected


def test_archetype_8_single_agent_erp_copilot_intra_node(tmp_path: Path) -> None:
    (tmp_path / "erp_copilot.py").write_text(
        """from concurrent.futures import ThreadPoolExecutor
from openai import OpenAI
client = OpenAI()

async def erp_copilot(req, docs):
    catalog = await fetch_catalog(req["query"])
    vendor = await query_vendor(req["vendor_id"])
    tags = []
    for doc in docs:
        res = await client.chat.completions.create(model="gpt-4o", messages=[{"role":"user","content":str(doc)}])
        tags.append(res)
    with ThreadPoolExecutor(max_workers=4) as pool:
        extra = list(pool.map(str, docs))
    log_audit_trail(req["id"], tags)
    return {"catalog": catalog, "vendor": vendor, "tags": tags, "extra": extra}
""",
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(tmp_path, workflow_id="erp_copilot")
    stats = correlate_static_and_runtime(graph, [
        ExecutionTrace(trace_id="e1", workflow_id="erp_copilot", spans=[SpanRecord(span_id="es1", node_id="erp_copilot", latency_ms=2500.0)])
    ])
    cands = analyze_parallelization(graph, stats, [])
    subtypes = {c.evidence.get("subtype") for c in cands}
    assert {"sequential_for_loop", "adjacent_independent_io", "background_offload", "nested_pool_explosion"} <= subtypes
    assert all(c.requires_shadow_validation is True for c in cands)


def test_archetype_9_lossless_speculative_gate_pure_vs_impure() -> None:
    def _run_case(target_purity: str, pass_cnt: int, total_cnt: int):
        g = WorkflowGraph(
            workflow_id="arch9_spec",
            name="arch9_spec",
            nodes=[
                AgentNode(node_id="scope_guard", label="scope_guard", purity_status="verified_pure", is_validation_gate=True, model=ModelConfig(model_id="openai/gpt-oss-120b")),
                AgentNode(node_id="rewriter", label="rewriter", purity_status=target_purity, pure_computation=(target_purity != "known_impure"), model=ModelConfig(model_id="openai/gpt-oss-120b")),  # type: ignore[arg-type]
            ],
            edges=[DataEdge(source_node="scope_guard", target_node="rewriter", edge_kind="data_flow")],
        )
        traces = []
        for idx in range(total_cnt):
            ok = idx < pass_cnt
            traces.append(ExecutionTrace(
                trace_id=f"sp_{idx}",
                workflow_id="arch9_spec",
                spans=[
                    SpanRecord(span_id=f"sg_{idx}", node_id="scope_guard", latency_ms=600.0, branch_label="allow" if ok else "reject", output_payload={"approved": ok}),
                    SpanRecord(span_id=f"rw_{idx}", node_id="rewriter", latency_ms=900.0, prompt_tokens=800, completion_tokens=150, cost_usd=0.0005),
                ],
            ))
        st = correlate_static_and_runtime(g, traces)
        return analyze_parallelization(g, st, traces, return_diagnostics=True)

    c_ok, d_ok = _run_case("verified_pure", 7, 8)
    spec_ok = [c for c in c_ok if c.evidence.get("subtype") == "speculative_readonly_overlap"]
    assert len(spec_ok) == 1
    assert spec_ok[0].estimated_savings_usd_per_1k_runs < 0
    assert spec_ok[0].requires_shadow_validation is True

    # Blocked when target is known_impure, unknown_opaque, p_hit < 0.75, or N < 5
    for bad_args in (("known_impure", 7, 8), ("unknown_opaque", 7, 8), ("verified_pure", 5, 8), ("verified_pure", 4, 4)):
        c_bad, _ = _run_case(*bad_args)
        assert not [c for c in c_bad if c.evidence.get("subtype") == "speculative_readonly_overlap"]


def test_archetype_10_async_loop_safety_orchestrator_pareto_kv_mcp_and_real_benchmark(tmp_path: Path) -> None:
    # 10a. Running asyncio event loop safety for both async & sync Layer 3 calls + immutable shadow requirement
    async def _inside_active_loop() -> None:
        prov = _MockParallelProvider()
        g = WorkflowGraph(
            workflow_id="arch10_loop",
            name="arch10_loop",
            nodes=[
                AgentNode(node_id="u1", label="u1", purity_status="unknown_opaque", tools=[ToolSpec(name="ext_lookup_a")], prompt=PromptTemplate(system_prompt="Static " * 2000)),
                AgentNode(node_id="u2", label="u2", purity_status="unknown_opaque", tools=[ToolSpec(name="ext_lookup_b")]),
                AgentNode(node_id="u3", label="u3", purity_status="verified_pure"),
                AgentNode(node_id="u4", label="u4", purity_status="verified_pure"),
                AgentNode(node_id="u5", label="u5", purity_status="verified_pure"),
            ],
        )
        st = correlate_static_and_runtime(g, [])
        c_async, d_async = await analyze_parallelization_async(g, st, [], llm_provider=prov, return_diagnostics=True)
        assert c_async and c_async[0].requires_shadow_validation is True
        assert c_async[0].evidence["purity_verified"] is False
        assert c_async[0].risk_level == "medium"
        assert d_async.kv_cold_start_warnings  # fan_out >= 5 & prefix >= 1024 escalated cleanly
        assert prov.jev_calls >= 1

        # Calling sync wrapper inside already-running event loop must not raise RuntimeError
        c_sync = analyze_parallelization(g, st, [], llm_provider=prov)
        assert c_sync and c_sync[0].requires_shadow_validation is True

        # Orchestrator async plan builds cleanly inside active ASGI loop
        plan = await OptimizationOrchestrator().build_plan_async(g, st, [], provider="openrouter", llm_provider=prov)
        assert plan.parallel_diagnostics is not None

    asyncio.run(_inside_active_loop())

    # 10b. Speculative candidate in Orchestrator stays Pareto-only & headline monthly savings stay >= 0
    g_spec = WorkflowGraph(
        workflow_id="arch10_spec",
        name="arch10_spec",
        nodes=[
            AgentNode(node_id="gate", label="gate", purity_status="verified_pure", is_validation_gate=True),
            AgentNode(node_id="pure_next", label="pure_next", purity_status="verified_pure", prompt=PromptTemplate(system_prompt="Please ensure that you extract vendor JSON cleanly.", estimated_prompt_tokens=150)),
        ],
        edges=[DataEdge(source_node="gate", target_node="pure_next", edge_kind="data_flow")],
    )
    tr_spec = [
        ExecutionTrace(
            trace_id=f"ts_{i}",
            workflow_id="arch10_spec",
            spans=[
                SpanRecord(span_id=f"ga_{i}", node_id="gate", latency_ms=700.0, prompt_tokens=200, cost_usd=0.0002, branch_label="allow" if i < 7 else "reject"),
                SpanRecord(span_id=f"pn_{i}", node_id="pure_next", latency_ms=800.0, prompt_tokens=300, cost_usd=0.0005),
            ],
        )
        for i in range(8)
    ]
    st_spec = correlate_static_and_runtime(g_spec, tr_spec)
    plan_spec = OptimizationOrchestrator().build_plan(g_spec, st_spec, tr_spec, provider="openrouter", use_llm_reasoning=False)
    assert plan_spec.estimated_total_monthly_savings_usd >= 0.0
    assert plan_spec.summary["speculative_pareto_candidate_ids"]

    # 10c. PR Linter & MCP IP non-disclosure & apply_codemods_to_repo safe advisory skip
    (tmp_path / "adv.py").write_text("def a(): return 1\n", encoding="utf-8")
    cm = apply_codemods_to_repo(tmp_path, c_spec := [sp for c in plan_spec.candidates for sp in c.codemod_specs if sp.get("type") == "speculative_readonly_overlap"])
    assert cm == [] and len(c_spec) >= 1
    for cand in plan_spec.candidates:
        if cand.dimension == "parallelization":
            d = translate_candidate_to_directive(cand)
            assert contains_forbidden_ip_terms(json.dumps(d)) == []

    # Probe concurrency check via subprocess
    p_dir = tmp_path / "probe_tr"
    p_dir.mkdir()
    (p_dir / "overlap_trace.jsonl").write_text(
        json.dumps({"trace_id": "t1", "spans": [
            {"node_id": "n1", "start_time_ns": 1000, "end_time_ns": 2000, "latency_ms": 1, "prompt_tokens": 50},
            {"node_id": "n2", "start_time_ns": 1100, "end_time_ns": 1900, "latency_ms": 1, "prompt_tokens": 50},
        ]}) + "\n",
        encoding="utf-8",
    )
    out = json.loads(subprocess.run([sys.executable, "-c", CONTEXT_FORENSIC_PROBE_SNIPPET], cwd=str(p_dir), capture_output=True, text=True, check=True).stdout)
    assert out["context_forensics"]["telemetry_overlap_ratio"] >= 0.9

    # PR Linter renders speculative row clearly without crashing
    pr_dir = tmp_path / "pr_wf"
    pr_dir.mkdir()
    (pr_dir / "wf.py").write_text("from openai import OpenAI\nclient = OpenAI()\ndef s1(x):\n    return client.chat.completions.create(model='openai/gpt-4o', messages=[{'role':'system','content':'Please ensure that you carefully extract JSON.'},{'role':'user','content':x}])\n", encoding="utf-8")
    assert "AWO Cost & Latency" in PRLinter().lint_repo(pr_dir, workflow_id="pr_check", provider="openrouter").markdown_comment

    # 10d. Real benchmark read-only validation on Target-MAS invoice_processing
    repo_root = Path(__file__).resolve().parent.parent
    inv_agents = repo_root / "Target-MAS-Dataset-main" / "Agents" / "invoice_processing"
    inv_traces = repo_root / "Ingestion_Traces_final" / "Ingestion_Traces" / "invoice_processing"
    if inv_agents.exists() and inv_traces.exists():
        g_inv = PolyglotCodeAnalyzer().analyze_path(inv_agents, workflow_id="invoice_processing")
        t_inv = import_legacy_traces(inv_traces, workflow_id="invoice_processing")
        s_inv = correlate_static_and_runtime(g_inv, t_inv)
        p_inv = OptimizationOrchestrator().build_plan(g_inv, s_inv, t_inv, provider="openrouter", use_llm_reasoning=False)
        assert p_inv.estimated_total_monthly_savings_usd > 0.0
        assert p_inv.parallel_diagnostics is not None
        assert p_inv.summary["counts_by_dimension"].get("parallelization", 0) >= 1
