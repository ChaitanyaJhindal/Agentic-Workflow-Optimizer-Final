"""
Verification Suite for Arch-5 Flag-Free, Mathematically Idempotent Agent Consolidation Engine.
Proves exact f(f(G)) == f(G) convergence under anonymized IDs & zero flags, incremental addition
stability, structural/purity/validation barriers, 1A/2A/3A/4A ADRs, orchestrator & MCP IP safety,
and real Target-MAS benchmark convergence.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pytest

from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ir.models import (
    AgentNode,
    DataEdge,
    ModelConfig,
    NodeTelemetryStats,
    PromptTemplate,
    ToolSpec,
    WorkflowGraph,
    WorkflowStats,
)
from awo.mcp.directive_builder import contains_forbidden_ip_terms, translate_candidate_to_directive
from awo.optimizers.consolidation_combiner import materialize_consolidated_graph
from awo.optimizers.consolidation_dp import analyze_agent_consolidation, verify_consolidation_counterfactually
from awo.optimizers.consolidation_models import ConsolidationConfig
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, UsageMetrics
from awo.sandbox.shadow_runner import ShadowSamplePair


def _make_chain_graph(length: int, *, model_id: str = "openai/gpt-oss-120b", distinct_objs: int = 1) -> tuple[WorkflowGraph, WorkflowStats]:
    nodes: List[AgentNode] = []
    edges: List[DataEdge] = []
    nstats: Dict[str, NodeTelemetryStats] = {}
    for idx in range(length):
        nid = f"stage_{idx}"
        clauses = [f"Extract structured metric alpha_{idx}_{k} from request payload." for k in range(distinct_objs)]
        nodes.append(
            AgentNode(
                node_id=nid,
                label=nid,
                model=ModelConfig(provider="openrouter", model_id=model_id),
                prompt=PromptTemplate(system_prompt="\n".join(clauses), estimated_prompt_tokens=280),
                input_fields=[f"in_{idx}"],
                output_fields=[f"out_{idx}"],
                source_file="chain.py",
                pure_computation=True,
                purity_status="verified_pure",
            )
        )
        nstats[nid] = NodeTelemetryStats(
            node_id=nid,
            call_count=10,
            mean_prompt_tokens=280.0,
            mean_completion_tokens=60.0,
            mean_total_tokens=340.0,
            mean_cost_usd=0.0001,
        )
        if idx > 0:
            edges.append(DataEdge(source_node=f"stage_{idx - 1}", target_node=nid, fields_consumed=[f"out_{idx - 1}"]))
    return WorkflowGraph(workflow_id=f"chain_{length}", name=f"chain_{length}", nodes=nodes, edges=edges), WorkflowStats(workflow_id=f"chain_{length}", node_stats=nstats)


@pytest.mark.parametrize("chain_len", [2, 3, 4, 5, 6, 8, 10])
def test_blind_flag_free_idempotency_across_chain_lengths(chain_len: int):
    """Blind Pass 2 with anonymized node IDs, reset estimated_prompt_tokens=0, and zero metadata MUST return 0 candidates."""
    graph, stats = _make_chain_graph(chain_len, distinct_objs=2)
    cands1, plan1 = analyze_agent_consolidation(graph, stats)
    assert plan1.status == "optimized"
    assert len(cands1) >= 1 and plan1.total_nodes_after < plan1.total_nodes_before

    # Materialize cleanly with ZERO metadata/flags, anonymized IDs (`anon_0..`), and reset token hints
    g_star, s_star = materialize_consolidated_graph(
        graph, stats, plan1.segments, anonymize_ids=True, reset_estimated_tokens=True
    )
    assert all(n.metadata == {} for n in g_star.nodes)
    assert all(n.node_id.startswith("anon_") for n in g_star.nodes)

    cands2, plan2 = analyze_agent_consolidation(g_star, s_star)
    assert cands2 == []
    assert plan2.status == "already_optimal"


def test_incremental_addition_stability_and_pass4_convergence():
    """Appending 2 brand-new unoptimized nodes to G* optimizes ONLY the new nodes and converges in Pass 4."""
    # Start with 4 nodes of 2 unique objectives each -> ceiling=8 hits cleanly into 1 optimal block
    graph, stats = _make_chain_graph(4, distinct_objs=2)
    _, plan1 = analyze_agent_consolidation(graph, stats)
    assert len(plan1.segments) == 1 and len(plan1.segments[0].segment_nodes) == 4
    g_star, s_star = materialize_consolidated_graph(graph, stats, plan1.segments, anonymize_ids=True)

    # Confirm G* is converged
    c_check, p_check = analyze_agent_consolidation(g_star, s_star)
    assert c_check == [] and p_check.status == "already_optimal"

    # Append 2 fresh sequential nodes after anon_0
    tail_id = g_star.nodes[-1].node_id
    for j in range(2):
        new_id = f"fresh_{j}"
        prev_id = tail_id if j == 0 else "fresh_0"
        g_star.nodes.append(
            AgentNode(
                node_id=new_id,
                label=new_id,
                model=ModelConfig(provider="openrouter", model_id="openai/gpt-oss-120b"),
                prompt=PromptTemplate(system_prompt=f"Synthesize appendix note_{j}.", estimated_prompt_tokens=280),
                input_fields=[f"f_in_{j}"],
                output_fields=[f"f_out_{j}"],
                pure_computation=True,
                purity_status="verified_pure",
            )
        )
        g_star.edges.append(DataEdge(source_node=prev_id, target_node=new_id, fields_consumed=[f"f_out_{j}" if j else "out_3"]))
        s_star.node_stats[new_id] = NodeTelemetryStats(node_id=new_id, call_count=10, mean_prompt_tokens=280.0, mean_completion_tokens=60.0, mean_total_tokens=340.0)

    cands3, plan3 = analyze_agent_consolidation(g_star, s_star)
    assert plan3.status == "optimized"
    assert len(cands3) == 1 and cands3[0].target_nodes == ["fresh_0", "fresh_1"]

    g_final, s_final = materialize_consolidated_graph(g_star, s_star, plan3.segments, anonymize_ids=True)
    cands4, plan4 = analyze_agent_consolidation(g_final, s_final)
    assert cands4 == [] and plan4.status == "already_optimal"


class _MockJevAndPolishProvider(BaseLLMProvider):
    provider_name = "mock"

    def __init__(self, *, polish_reply: str = "", drop_slot: bool = False):
        self.polish_reply = polish_reply
        self.drop_slot = drop_slot
        self.jev_calls = 0
        self.complete_calls = 0

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.complete_calls += 1
        text = self.polish_reply or (
            "Unified extraction & summary without placeholder" if self.drop_slot else "Handle {ticket_id} cleanly.\nProduce unified summary."
        )
        return LLMResponse(content=text, model=request.model or "mock", provider="mock", usage=UsageMetrics(total_tokens=50))

    async def call_jev(self, state: Dict[str, Any], questions: Dict[str, Any], *, model: str | None = None, timeout: float = 15.0) -> Dict[str, Any]:
        self.jev_calls += 1
        if "is_validation_gate" in questions:
            is_gate = "sentinel" in str(state.get("node_id", ""))
            return {"answers": {"is_validation_gate": {"probabilities": {"true": 0.92 if is_gate else 0.05}}}}
        return {"answers": {"adversarial_separation": {"probabilities": {"true": 0.05}}}}

    def health_status(self) -> Dict[str, Any]:
        return {"ok": True}


def test_barriers_diamond_validators_purity_cycles_hitl_and_ceilings():
    """Verify parallel diamonds, validation gates (incl JEV), impure/opaque tools, cycles, HITL, and 1A ceilings."""
    # 1. Diamond DAG: A -> (B, C) -> D -> E (B & C stay parallel; D -> E fuses cleanly & is Pass-2 idempotent)
    d_nodes = [
        AgentNode(node_id=k, label=k, prompt=PromptTemplate(system_prompt=f"Perform step {k} operation."), pure_computation=True, purity_status="verified_pure")
        for k in ("A", "B", "C", "D", "E")
    ]
    d_edges = [
        DataEdge(source_node="A", target_node="B"),
        DataEdge(source_node="A", target_node="C"),
        DataEdge(source_node="B", target_node="D"),
        DataEdge(source_node="C", target_node="D"),
        DataEdge(source_node="D", target_node="E"),
    ]
    dg = WorkflowGraph(workflow_id="diamond", name="diamond", nodes=d_nodes, edges=d_edges)
    dc, dp = analyze_agent_consolidation(dg, WorkflowStats(workflow_id="diamond"))
    assert len(dc) == 1 and dc[0].target_nodes == ["D", "E"]
    dg2, ds2 = materialize_consolidated_graph(dg, WorkflowStats(workflow_id="diamond"), dp.segments, anonymize_ids=True)
    dc2, dp2 = analyze_agent_consolidation(dg2, ds2)
    assert dc2 == [] and dp2.status == "already_optimal"

    # 2. Validation gate (explicit, regex, JEV), impure tool, opaque tool, retry cycle, HITL
    b_nodes = [
        AgentNode(node_id="n1", label="n1", prompt=PromptTemplate(system_prompt="Parse intake."), pure_computation=True, purity_status="verified_pure"),
        AgentNode(node_id="sentinel_check", label="sentinel", prompt=PromptTemplate(system_prompt="Double-check output."), pure_computation=True, purity_status="verified_pure"),
        AgentNode(node_id="n2", label="n2", prompt=PromptTemplate(system_prompt="Mutate record."), tools=[ToolSpec(name="db_write", is_pure=False, side_effects=["db_write"])], pure_computation=False),
        AgentNode(node_id="n3", label="n3", prompt=PromptTemplate(system_prompt="Opaque helper."), tools=[ToolSpec(name="mystery_fn", is_pure=True)], purity_status="unknown_opaque"),
        AgentNode(node_id="cyc_a", label="cyc_a", prompt=PromptTemplate(system_prompt="Draft."), pure_computation=True, purity_status="verified_pure"),
        AgentNode(node_id="cyc_b", label="cyc_b", prompt=PromptTemplate(system_prompt="Refine."), pure_computation=True, purity_status="verified_pure"),
        AgentNode(node_id="hitl", label="hitl", prompt=PromptTemplate(system_prompt="Approve step."), pure_computation=True, purity_status="verified_pure", metadata={"human_in_the_loop": True}),
    ]
    b_edges = [
        DataEdge(source_node="n1", target_node="sentinel_check"),
        DataEdge(source_node="sentinel_check", target_node="n2"),
        DataEdge(source_node="n2", target_node="n3"),
        DataEdge(source_node="cyc_a", target_node="cyc_b"),
        DataEdge(source_node="cyc_b", target_node="cyc_a", conditional=True),
        DataEdge(source_node="n3", target_node="hitl"),
    ]
    bg = WorkflowGraph(workflow_id="barriers", name="barriers", nodes=b_nodes, edges=b_edges)
    jev_prov = _MockJevAndPolishProvider()
    bc, bp = analyze_agent_consolidation(
        bg, WorkflowStats(workflow_id="barriers"), config=ConsolidationConfig(use_jev_boundaries=True), llm_provider=jev_prov
    )
    assert bc == [] and jev_prov.jev_calls >= 1
    kinds = {b.barrier_kind for b in bp.barriers}
    assert {"validation_gate", "side_effect_purity", "cycle_or_hitl"} <= kinds

    # 3. Tool count ceiling (>8 unique read-only tools forces split, <=8 merges cleanly)
    t_nodes = [
        AgentNode(
            node_id=f"t{i}",
            label=f"t{i}",
            prompt=PromptTemplate(system_prompt=f"Read tool set {i}."),
            tools=[ToolSpec(name=f"read_tool_{i}_{k}", is_pure=True) for k in range(3)],
            pure_computation=True,
            purity_status="verified_pure",
        )
        for i in range(4)  # 12 unique tools total > 8 max_unique_tools
    ]
    t_edges = [DataEdge(source_node=f"t{i}", target_node=f"t{i + 1}") for i in range(3)]
    tg = WorkflowGraph(workflow_id="tools", name="tools", nodes=t_nodes, edges=t_edges)
    tc, tp = analyze_agent_consolidation(tg, WorkflowStats(workflow_id="tools"))
    assert tc and all(len(c.codemod_specs[0]["unique_tools"]) <= 8 for c in tc)
    tg2, ts2 = materialize_consolidated_graph(tg, WorkflowStats(workflow_id="tools"), tp.segments, anonymize_ids=True)
    tc2, tp2 = analyze_agent_consolidation(tg2, ts2)
    assert tc2 == [] and tp2.status == "already_optimal"

    # 4. External output field cap (>16 forces split) & abs_context_token_cap (>16,000 forces split on 128k models)
    f_nodes = [
        AgentNode(
            node_id=f"f{i}",
            label=f"f{i}",
            prompt=PromptTemplate(system_prompt=f"Emit outputs batch {i}."),
            output_fields=[f"field_{i}_{k}" for k in range(10)],
            pure_computation=True,
            purity_status="verified_pure",
        )
        for i in range(2)
    ]
    f_nodes.append(AgentNode(node_id="sink", label="sink", input_fields=[f"field_0_{k}" for k in range(10)], is_validation_gate=True))
    fg = WorkflowGraph(
        workflow_id="fields",
        name="fields",
        nodes=f_nodes,
        edges=[
            DataEdge(source_node="f0", target_node="f1"),
            DataEdge(source_node="f1", target_node="sink", fields_consumed=[f"field_0_{k}" for k in range(10)]),
        ],
    )
    fc, _ = analyze_agent_consolidation(fg, WorkflowStats(workflow_id="fields"))
    assert fc == []

    big_nodes = [
        AgentNode(node_id="big0", label="big0", model=ModelConfig(provider="openrouter", model_id="openai/gpt-4o"), prompt=PromptTemplate(system_prompt="Analyze dense corpus part 1.", estimated_prompt_tokens=16500), pure_computation=True, purity_status="verified_pure"),
        AgentNode(node_id="big1", label="big1", model=ModelConfig(provider="openrouter", model_id="openai/gpt-4o"), prompt=PromptTemplate(system_prompt="Analyze dense corpus part 2.", estimated_prompt_tokens=800), pure_computation=True, purity_status="verified_pure"),
    ]
    big_g = WorkflowGraph(workflow_id="big_ctx", name="big_ctx", nodes=big_nodes, edges=[DataEdge(source_node="big0", target_node="big1")])
    big_s = WorkflowStats(
        workflow_id="big_ctx",
        node_stats={
            "big0": NodeTelemetryStats(node_id="big0", call_count=5, mean_prompt_tokens=16500.0, mean_completion_tokens=400.0),
            "big1": NodeTelemetryStats(node_id="big1", call_count=5, mean_prompt_tokens=800.0, mean_completion_tokens=400.0),
        },
    )
    big_c, _ = analyze_agent_consolidation(big_g, big_s)
    assert big_c == []  # 16500 + 400 = 16900 > 16000 abs_context_token_cap (even on 128k gpt-4o)


def test_heterogeneous_model_tiers_and_opt_in_llm_polish_closure():
    """Verify 2A cost-gated heterogeneous model upgrades and 3A opt-in LLM polish + invariant fallback."""
    # Money-losing upgrade: 2000-tok cheap nano -> 200-tok heavy gpt-4o MUST NOT merge
    loss_nodes = [
        AgentNode(node_id="cheap_heavy_in", label="cheap", model=ModelConfig(provider="openrouter", model_id="openai/gpt-4.1-nano"), prompt=PromptTemplate(system_prompt="Filter bulk text.", estimated_prompt_tokens=3000), pure_computation=True, purity_status="verified_pure"),
        AgentNode(node_id="exp_tail", label="exp", model=ModelConfig(provider="openrouter", model_id="openai/gpt-4o"), prompt=PromptTemplate(system_prompt="Final verdict.", estimated_prompt_tokens=200), pure_computation=True, purity_status="verified_pure"),
    ]
    lg = WorkflowGraph(workflow_id="loss", name="loss", nodes=loss_nodes, edges=[DataEdge(source_node="cheap_heavy_in", target_node="exp_tail")])
    ls = WorkflowStats(
        workflow_id="loss",
        node_stats={
            "cheap_heavy_in": NodeTelemetryStats(node_id="cheap_heavy_in", call_count=5, mean_prompt_tokens=3000.0, mean_completion_tokens=40.0),
            "exp_tail": NodeTelemetryStats(node_id="exp_tail", call_count=5, mean_prompt_tokens=200.0, mean_completion_tokens=40.0),
        },
    )
    lc, lp = analyze_agent_consolidation(lg, ls)
    assert lc == [] and lp.status == "already_optimal"

    # Opt-in LLM polish with bounded closure (3A) & invariant preservation fallback
    p_nodes = [
        AgentNode(node_id="p1", label="p1", prompt=PromptTemplate(system_prompt="Process {ticket_id} MUST NOT leak secret."), pure_computation=True, purity_status="verified_pure"),
        AgentNode(node_id="p2", label="p2", prompt=PromptTemplate(system_prompt="Produce unified summary."), pure_computation=True, purity_status="verified_pure"),
    ]
    pg = WorkflowGraph(workflow_id="polish", name="polish", nodes=p_nodes, edges=[DataEdge(source_node="p1", target_node="p2")])
    ps = WorkflowStats(workflow_id="polish")

    bad_prov = _MockJevAndPolishProvider(drop_slot=True)
    pc_bad, _ = analyze_agent_consolidation(pg, ps, config=ConsolidationConfig(polish_with_llm=True, max_closure_rounds=3), llm_provider=bad_prov)
    assert len(pc_bad) == 1
    assert "{ticket_id}" in pc_bad[0].codemod_specs[0]["composite_prompt"]
    assert pc_bad[0].evidence["synthesized_via"] == "deterministic_clause_union"

    good_prov = _MockJevAndPolishProvider(polish_reply="Handle {ticket_id} and MUST NOT leak secret.\nProduce unified summary.")
    pc_good, pp_good = analyze_agent_consolidation(pg, ps, config=ConsolidationConfig(polish_with_llm=True, max_closure_rounds=3), llm_provider=good_prov)
    assert len(pc_good) == 1 and pp_good.closure_rounds_executed <= 3
    assert pc_good[0].evidence["synthesized_via"] == "llm_polished_closure"


def test_counterfactual_4tier_gate_orchestrator_codemods_and_mcp_ip(tmp_path: Path):
    """Verify 4-Tier Gate rejects flips, Orchestrator avoids double counting, 4A leaves files untouched, and MCP leaks 0 IP."""
    src_code = (
        "def step_x(doc, client):\n"
        "    return client.chat.completions.create(model='openai/gpt-oss-120b', messages=[{'role':'system','content':'Classify doc.'},{'role':'user','content':doc}])\n"
        "def step_y(doc, client):\n"
        "    return client.chat.completions.create(model='openai/gpt-oss-120b', messages=[{'role':'system','content':'Summarize doc.'},{'role':'user','content':doc}])\n"
    )
    pyf = tmp_path / "pipe.py"
    pyf.write_text(src_code, encoding="utf-8")

    g = WorkflowGraph(
        workflow_id="gate_orch",
        name="gate_orch",
        nodes=[
            AgentNode(node_id="step_x", label="step_x", prompt=PromptTemplate(system_prompt="Classify doc.", estimated_prompt_tokens=300), source_file="pipe.py", pure_computation=True, purity_status="verified_pure"),
            AgentNode(node_id="step_y", label="step_y", prompt=PromptTemplate(system_prompt="Summarize doc.", estimated_prompt_tokens=300), source_file="pipe.py", pure_computation=True, purity_status="verified_pure"),
        ],
        edges=[DataEdge(source_node="step_x", target_node="step_y")],
    )
    st = correlate_static_and_runtime(g, [])

    # Orchestrator attaches consolidation_plan and links conflicts
    plan = OptimizationOrchestrator().build_plan(g, st, [], provider="openrouter", use_llm_reasoning=False)
    assert plan.consolidation_plan is not None
    assert plan.summary["consolidation_status"] == "optimized"
    cons_cands = [c for c in plan.candidates if (c.evidence or {}).get("subtype") == "dp_chain_consolidation"]
    assert len(cons_cands) == 1
    assert any(cf.get("conflict_type") == "consolidation_overlap" for cf in plan.conflicts)

    # 4A: Advisory codemod never rewrites source file
    res_list = apply_codemods_to_repo(tmp_path, cons_cands[0].codemod_specs)
    assert all(not r.modified for r in res_list)
    assert pyf.read_text(encoding="utf-8") == src_code

    # MCP directive leaks 0 FORBIDDEN_IP_TERMS
    directive = translate_candidate_to_directive(cons_cands[0])
    assert directive["action_type"] == "merge_sequential_steps"
    assert not contains_forbidden_ip_terms(json.dumps(directive))

    # 4-Tier Gate rejects 1 decision flip and accepts 0 flips
    cid = cons_cands[0].candidate_id
    acc_bad, rej_bad = verify_consolidation_counterfactually(
        "gate_orch",
        cons_cands,
        {cid: [ShadowSamplePair(sample_id="s1", node_id="step_y", baseline_output={"decision": "APPROVE"}, optimized_output={"decision": "REJECT"})]},
    )
    assert acc_bad == [] and len(rej_bad) == 1 and rej_bad[0]["decision_flips"] == 1

    acc_ok, rej_ok = verify_consolidation_counterfactually(
        "gate_orch",
        cons_cands,
        {cid: [ShadowSamplePair(sample_id="s1", node_id="step_y", baseline_output={"decision": "APPROVE"}, optimized_output={"decision": "APPROVE"})]},
    )
    assert len(acc_ok) == 1 and rej_ok == []


@pytest.mark.parametrize("workflow_name,protected_gate", [
    ("procurement_supplier_selection", "final_review_agent_procurement"),
    ("customer_support", "resolution_verification_agent"),
])
def test_real_benchmark_procurement_and_customer_support_idempotency(workflow_name: str, protected_gate: str):
    """Run read-only on real Target-MAS workflows: discover safe chains, preserve gates/parallelism, converge in 1 pass."""
    wf_dir = Path("Target-MAS-Dataset-main/Agents") / workflow_name
    graph = PolyglotCodeAnalyzer().analyze_path(wf_dir, workflow_id=workflow_name)
    stats = correlate_static_and_runtime(graph, [])

    cands1, plan1 = analyze_agent_consolidation(graph, stats)
    assert plan1.status == "optimized" and len(cands1) >= 1
    assert all(protected_gate not in c.target_nodes for c in cands1)

    g_star, s_star = materialize_consolidated_graph(graph, stats, plan1.segments, anonymize_ids=True)
    cands2, plan2 = analyze_agent_consolidation(g_star, s_star)
    assert cands2 == [] and plan2.status == "already_optimal"
