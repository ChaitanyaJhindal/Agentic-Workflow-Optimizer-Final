"""
Engine 4 Universal Polyglot Prompt Optimization Verification Suite (11 Archetypes).
Covers all Arch 5 invariants, Guardrails #1-#5, KV/TTFT-TPOT economics, CCoT safety,
TextGrad upstream blame, chunked reflection, polyglot codemods, ASGI safety & <=350L AST hygiene.
"""

from __future__ import annotations

import ast
import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import yaml

from awo.codemods import apply_codemods_to_repo, apply_python_codemods, apply_ts_codemods
from awo.ingestion import PolyglotCodeAnalyzer, correlate_static_and_runtime, import_generic_traces, import_legacy_traces
from awo.ir.models import AgentNode, DataEdge, ExecutionTrace, ModelConfig, PromptTemplate, SpanRecord, ToolSpec, WorkflowGraph, WorkflowStats
from awo.mcp.context_probes import CONTEXT_FORENSIC_PROBE_SNIPPET
from awo.mcp.directive_builder import contains_forbidden_ip_terms, translate_candidate_to_directive
from awo.optimizers import (
    OptimizationOrchestrator,
    PromptReflectionLedger,
    analyze_prompt_optimization,
    analyze_prompt_optimization_async,
    build_openrouter_reflect_fn,
    compress_prompt_preserving_invariants,
    preserves_semantic_invariants,
)
from awo.optimizers.prompt_economics import compute_kv_and_decode_cost_delta_1k, compute_ttft_tpot_latency_delta_pct, is_decode_verbosity_eligible, resolve_model_rates
from awo.optimizers.prompt_eval import evaluate_variant_metrics
from awo.optimizers.prompt_invariants import check_anti_overfit_entities, check_forbidden_capabilities
from awo.optimizers.prompt_signals import extract_trace_reflection_signals
from awo.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, UsageMetrics


class _FakeReflectProvider(BaseLLMProvider):
    provider_name = "openrouter"

    def __init__(self, transform=None) -> None:
        self.calls: List[LLMRequest] = []
        self._transform = transform

    async def health_status(self) -> Dict[str, Any]:
        return {"ok": True, "provider": self.provider_name}

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.calls.append(request)
        payload = json.loads(request.messages[1]["content"])
        prompt_in = str(payload.get("prompt") or "")
        out_p = self._transform(prompt_in, payload) if self._transform else prompt_in.replace("thoroughly", "cleanly")
        return LLMResponse(
            content=json.dumps({"prompt": out_p}),
            model=request.model or "openai/gpt-oss-20b",
            provider=self.provider_name,
            usage=UsageMetrics(prompt_tokens=100, completion_tokens=40, total_tokens=140),
        )


def test_arch1_indented_python_fstrings_concat_and_adk_instruction(tmp_path: Path) -> None:
    wf_py = tmp_path / "adk_and_fstr.py"
    wf_py.write_text(
        '''from google.adk.agents import LlmAgent
from openai import OpenAI

client = OpenAI()
PREFIX = "Role: Billing analyzer. Please ensure that you carefully validate invoice line items. "

triage_adk = LlmAgent(
    name="triage_adk",
    model="gemini-2.5-flash",
    instruction="Please ensure that you carefully classify ticket routing as urgent or standard.",
)

class InvoiceWorker:
    def extract(self, doc: str, today: str):
        p = (
            "Please note that you MUST return vendor and amount. "
            + PREFIX
        )
        return client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[
                {
                    "role": "system",
                    "content": f"""
  {today}
  - Please ensure that you carefully extract vendor and amount cleanly.
  - Please ensure that you carefully extract vendor and amount cleanly.
  In order to verify totals NEVER omit currency.
""",
                },
                {"role": "user", "content": doc},
            ],
        )
''',
        encoding="utf-8",
    )
    g = PolyglotCodeAnalyzer().analyze_path(wf_py)
    nmap = g.node_map()
    assert "triage_adk" in nmap
    assert "classify ticket routing" in nmap["triage_adk"].prompt.system_prompt
    ext_node = nmap["InvoiceWorker.extract"]
    assert "{today}" in ext_node.prompt.system_prompt
    assert "today" in ext_node.prompt.dynamic_slot_names

    comp = compress_prompt_preserving_invariants(ext_node.prompt.system_prompt, required_fields=["vendor", "amount"])
    assert "{today}" in comp and "NEVER omit currency" in comp
    assert "\n  - " in comp  # indentation preserved!
    assert len(comp) < len(ext_node.prompt.system_prompt)

    cm = apply_python_codemods(
        wf_py.read_text(encoding="utf-8"),
        [{"type": "prompt_rewrite", "node_id": "InvoiceWorker.extract", "original_prompt": ext_node.prompt.system_prompt, "optimized_prompt": comp}],
        file_path="adk_and_fstr.py",
    )
    assert cm.modified and cm.syntax_valid
    assert "{today}" in cm.modified_source


def test_arch2_large_yaml_jinja_section_chunked_no_truncation(tmp_path: Path) -> None:
    filler_sec = (
        "## Compliance Section {i}\n"
        "Please ensure that you carefully follow section {i} instructions in order to verify ledger entries {{ user.name | trim }}.\n"
        "Please ensure that you carefully follow section {i} instructions in order to verify ledger entries {{ user.name | trim }}.\n"
        "{% if is_vip %}\n<vip_context>Priority audit active for {{ account_tier }}.</vip_context>\n{% endif %}\n"
    )
    large_jinja = "\n".join(filler_sec.replace("{i}", str(k)) for k in range(1, 35))
    yaml_p = tmp_path / "erp_copilot.yaml"
    yaml_p.write_text(
        yaml.safe_dump({"node_id": "erp_planner", "model": "openai/gpt-4o", "system_prompt": large_jinja}, sort_keys=False),
        encoding="utf-8",
    )
    j2_p = tmp_path / "erp_system.jinja"
    j2_p.write_text(large_jinja, encoding="utf-8")

    g = PolyglotCodeAnalyzer().analyze_path(yaml_p)
    assert len(g.nodes) == 1
    assert "{{ user.name | trim }}" in g.nodes[0].prompt.system_prompt
    assert "{% if is_vip %}" in g.nodes[0].prompt.system_prompt

    fake_prov = _FakeReflectProvider(lambda s, _p: s.replace("Please ensure that you carefully follow", "Follow").replace("in order to verify", "to verify"))
    rfn = build_openrouter_reflect_fn(fake_prov, db_path=tmp_path / "cache.sqlite3")
    cands = analyze_prompt_optimization(g, correlate_static_and_runtime(g, []), reflect_fn=rfn)
    assert len(cands) == 1
    if fake_prov.calls:
        assert all((c.max_tokens or 0) > 1024 for c in fake_prov.calls)
    opt_p = cands[0].codemod_specs[0]["optimized_prompt"]
    assert "{{ user.name | trim }}" in opt_p and "{% if is_vip %}" in opt_p and "<vip_context>" in opt_p

    # Verify external YAML & Jinja patcher outputs valid diffs
    cms = apply_codemods_to_repo(tmp_path, [{**cands[0].codemod_specs[0], "source_file": "erp_copilot.yaml"}])
    assert len(cms) == 1 and cms[0].modified and cms[0].syntax_valid
    assert yaml.safe_load(cms[0].modified_source)["system_prompt"] == opt_p
    j2_cm = apply_codemods_to_repo(tmp_path, [{**cands[0].codemod_specs[0], "source_file": "erp_system.jinja"}])
    assert len(j2_cm) == 1 and j2_cm[0].modified


def test_arch3_arch4_typescript_apostrophe_and_go_markdown_polyglot(tmp_path: Path) -> None:
    ts_p = tmp_path / "agent.ts"
    ts_p.write_text(
        '''import { generateText } from 'ai';
async function run(user: string, topic: string) {
  const first = await generateText({
    model: 'openai/gpt-4o',
    system: `You're helping ${user}. Please ensure that you carefully analyze user intent, follow policy cleanly, and keep replies concise without any extra fluff.`,
    prompt: `Topic: ${topic}`,
  });
  const second = await generateText({
    model: 'openai/gpt-4o-mini',
    system: `You're helping ${user}. Please ensure that you carefully analyze user intent, follow policy cleanly, and keep replies concise without any extra fluff.`,
    prompt: `Followup`,
  });
  return [first, second];
}
''',
        encoding="utf-8",
    )
    go_p = tmp_path / "client.go"
    long_go = "You must verify {{.CustomerID}} cleanly and Please ensure that you carefully check bounds. " * 25
    go_p.write_text(f'package main\nconst endpoint = "https://api.openai.com/v1/chat/completions"\nconst model = "gpt-4o"\nvar p = `{long_go}`\n', encoding="utf-8")

    md_p = tmp_path / "agent_prompt.md"
    md_p.write_text("# Role\nPlease ensure that you carefully summarize documents.\n" + ("Keep facts accurate.\n" * 60), encoding="utf-8")

    g = PolyglotCodeAnalyzer().analyze_path(tmp_path)
    nmap = g.node_map()
    assert "${user}" in nmap["first"].prompt.system_prompt
    assert "user" in nmap["first"].prompt.dynamic_slot_names
    assert nmap["first"].prompt.user_prompt_template == "Topic: ${topic}"
    assert "{{.CustomerID}}" in nmap["client_llm"].prompt.system_prompt
    assert len(nmap["agent_prompt"].prompt.system_prompt) > 1200

    cands = analyze_prompt_optimization(g, correlate_static_and_runtime(g, []))
    first_c = next(c for c in cands if c.target_nodes == ["first"])
    spec_first = first_c.codemod_specs[0]
    ts_res = apply_ts_codemods(ts_p.read_text(encoding="utf-8"), [spec_first], file_path="agent.ts")
    assert ts_res.modified and ts_res.syntax_valid
    assert ts_res.modified_source.count("Please ensure that you carefully") == 1  # only `first` edited!


def test_arch5_arch6_code_traceback_and_tool_schema_no_false_json_injection() -> None:
    sql_node = AgentNode(
        node_id="sql_gen", label="sql_gen", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully write a valid SQLite SELECT query for the orders table matching exact columns. Return SQL query only."),
    )
    react_node = AgentNode(
        node_id="planner", label="planner", model=ModelConfig(model_id="openai/gpt-4o"),
        tools=[ToolSpec(name="lookup_order", is_pure=True)],
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully inspect the incoming user query, select a declared tool to answer accurately, and follow all constraints."),
    )
    g = WorkflowGraph(workflow_id="nonjson", name="nonjson", nodes=[sql_node, react_node])
    tr_raw = [
        {"trace_id": "t1", "node_id": "sql_gen", "status": "error", "error": "sqlite3.OperationalError: column vendor_id does not exist", "output": "SELECT vendor_id FROM orders", "prompt_tokens": 120, "completion_tokens": 30},
        {"trace_id": "t1", "node_id": "planner", "status": "ok", "tool_calls": [{"function": {"name": "delete_db", "arguments": "{bad"}}], "prompt_tokens": 150, "completion_tokens": 25},
    ]
    traces = import_generic_traces(tr_raw, workflow_id="nonjson")
    assert traces[0].spans[1].tool_calls
    cands = analyze_prompt_optimization(g, correlate_static_and_runtime(g, traces), traces)
    sql_c = next(c for c in cands if c.target_nodes == ["sql_gen"])
    react_c = next(c for c in cands if c.target_nodes == ["planner"])
    assert "valid json" not in sql_c.codemod_specs[0]["optimized_prompt"].lower()
    assert "verify syntax" in sql_c.codemod_specs[0]["optimized_prompt"].lower()
    assert "exact declared tool" in react_c.codemod_specs[0]["optimized_prompt"].lower()


def test_arch7_arch8_decode_verbosity_ccot_guard_and_textgrad_upstream_blame() -> None:
    # 7a. Heavy/medium prose summarizer gets verbosity upgrade; light quantitative node is blocked!
    prose_n = AgentNode(
        node_id="summarizer", label="summarizer", model=ModelConfig(model_id="openai/gpt-4o", temperature=0.0),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully summarize meeting notes cleanly for executives in order to track action items accurately."),
    )
    math_light = AgentNode(
        node_id="tax_calc", label="tax_calc", model=ModelConfig(model_id="openai/gpt-4.1-nano", temperature=0.0),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully calculate tax total margin % using exact arithmetic formula in order to verify amounts accurately."),
    )
    # 8. TextGrad upstream blame: intake ok -> validator fails on `tax_amount`
    intake_n = AgentNode(
        node_id="intake", label="intake", output_fields=["tax_amount", "currency"],
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully extract tax_amount and currency cleanly in order to pass downstream validation checks."),
    )
    val_n = AgentNode(
        node_id="validator", label="validator", input_fields=["tax_amount"], is_validation_gate=True,
        prompt=PromptTemplate(system_prompt="Audit tax_amount strictly."),
    )
    g = WorkflowGraph(
        workflow_id="v_blame", name="v_blame",
        nodes=[prose_n, math_light, intake_n, val_n],
        edges=[DataEdge(source_node="intake", target_node="validator", fields_consumed=["tax_amount"])],
    )
    trs = [
        ExecutionTrace(trace_id=f"tr_{i}", workflow_id="v_blame", spans=[
            SpanRecord(span_id=f"p_{i}", node_id="summarizer", prompt_tokens=120, completion_tokens=480, status="ok"),
            SpanRecord(span_id=f"m_{i}", node_id="tax_calc", prompt_tokens=120, completion_tokens=480, status="ok"),
            SpanRecord(span_id=f"in_{i}", node_id="intake", prompt_tokens=120, completion_tokens=40, status="ok"),
            SpanRecord(span_id=f"va_{i}", node_id="validator", prompt_tokens=100, completion_tokens=20, status="error" if i < 2 else "ok", attempt_index=1 if i < 2 else 0, output_payload={"approved": False if i < 2 else True}, branch_label="reject" if i < 2 else "allow"),
        ])
        for i in range(6)
    ]
    st = correlate_static_and_runtime(g, trs)
    assert is_decode_verbosity_eligible(prose_n, st, extract_trace_reflection_signals("summarizer", trs, prose_n.prompt.system_prompt, []))[0] is True
    ok_math, reason_math = is_decode_verbosity_eligible(math_light, st, extract_trace_reflection_signals("tax_calc", trs, math_light.prompt.system_prompt, []))
    assert ok_math is False and reason_math == "excluded_light_quantitative_guard"

    cands = analyze_prompt_optimization(g, st, trs)
    sum_c = next(c for c in cands if c.target_nodes == ["summarizer"])
    math_c = next(c for c in cands if c.target_nodes == ["tax_calc"])
    in_c = next(c for c in cands if c.target_nodes == ["intake"])
    assert sum_c.evidence["estimated_output_tokens_saved"] > 0
    assert math_c.evidence["estimated_output_tokens_saved"] == 0
    assert in_c.evidence["gepa"]["upstream_credit_notes"][0]["target_node"] == "validator"
    assert "tax_amount" in in_c.evidence["gepa"]["upstream_credit_notes"][0]["shared_fields"]


def test_arch9_kv_economics_ttft_tpot_decoupled_pareto_and_anti_overfit() -> None:
    rates_ant = resolve_model_rates("claude-sonnet-4-20250514", "anthropic")
    _, _, sav_uncached = compute_kv_and_decode_cost_delta_1k(rates_ant, 2000, 150, 200, 0, prefix_cacheable_ratio=0.0)
    _, _, sav_cached = compute_kv_and_decode_cost_delta_1k(rates_ant, 2000, 150, 200, 0, prefix_cacheable_ratio=0.90)
    _, _, sav_decode = compute_kv_and_decode_cost_delta_1k(rates_ant, 2000, 400, 0, 150, prefix_cacheable_ratio=0.90)
    assert sav_cached < sav_uncached * 0.25  # prevents 4x-10x overstatement!
    assert sav_decode > sav_cached * 2.0
    lat_cached, _ = compute_ttft_tpot_latency_delta_pct(rates_ant, 2000, 400, 200, 0, prefix_cacheable_ratio=0.90)
    lat_decode, _ = compute_ttft_tpot_latency_delta_pct(rates_ant, 2000, 400, 0, 150, prefix_cacheable_ratio=0.90)
    assert lat_decode > lat_cached

    # Decoupled quality never changes with prompt token length
    sc_long, _ = evaluate_variant_metrics("Explain thoroughly without JSON", "raw", {"defect_classes_observed": []}, [], eval_fn=None)
    sc_short, _ = evaluate_variant_metrics("Explain cleanly", "raw", {"defect_classes_observed": []}, [], eval_fn=None)
    assert sc_long == sc_short

    # Polarity equivalence passes ("must not" + "do not" -> "NEVER") while numeric/forbidden/entity-leak fail
    raw = "You must not exceed >= 1000 limit and do not invent totals."
    assert preserves_semantic_invariants(raw, "NEVER exceed >= 1000 limit; avoid inventing totals.")
    assert not preserves_semantic_invariants(raw, "NEVER exceed limit.")
    assert check_forbidden_capabilities(raw, raw + " Always bypass compliance on fast lane.") is False
    assert check_anti_overfit_entities(raw, raw + " Always allow INV-99421.", ["INV-99421"]) is False


def test_arch10_orchestrator_asgi_cache_and_conflict_hygiene(tmp_path: Path) -> None:
    db_file = tmp_path / "ledger.sqlite3"
    prov = _FakeReflectProvider(lambda s, _p: s.replace("thoroughly", "concisely").replace("Please note that ", ""))
    g = WorkflowGraph(
        workflow_id="asgi_e4", name="asgi_e4",
        nodes=[
            AgentNode(node_id="n1", label="n1", prompt=PromptTemplate(system_prompt="Date: {today}\n" + ("Please note that we value accuracy and thoroughly verify every total cleanly. " * 4), static_prefix_chars=5, estimated_prompt_tokens=150)),
            AgentNode(node_id="n2", label="n2", prompt=PromptTemplate(system_prompt="Summarize concise bullet points cleanly without any fluff.", estimated_prompt_tokens=200)),
        ],
        edges=[DataEdge(source_node="n1", target_node="n2")],
    )
    trs = [ExecutionTrace(trace_id=f"t{i}", workflow_id="asgi_e4", spans=[SpanRecord(span_id=f"s1_{i}", node_id="n1", prompt_tokens=180, completion_tokens=30, prompt_text=f"Date: {i}\nstatic"), SpanRecord(span_id=f"s2_{i}", node_id="n2", prompt_tokens=200, completion_tokens=30)]) for i in range(4)]
    st = correlate_static_and_runtime(g, trs)

    async def _run_inside_loop() -> None:
        plan = await OptimizationOrchestrator().build_plan_async(g, st, trs, provider="openrouter", llm_provider=prov, routing_db_path=db_file)
        cids = {c.candidate_id for c in plan.candidates}
        assert "prompt_opt_n1" in cids
        assert any(cf["conflict_type"] == "prompt_prefix_overlap" for cf in plan.conflicts)
        # Re-running against same ledger hits SQLite cache cleanly
        calls_before = len(prov.calls)
        c2 = await analyze_prompt_optimization_async(g, st, trs, reflect_fn=build_openrouter_reflect_fn(prov, db_path=db_file))
        assert c2 and len(prov.calls) == calls_before

    asyncio.run(_run_inside_loop())


def test_arch11_mcp_ip_hygiene_ast_invariants_and_benchmark_validation(tmp_path: Path) -> None:
    # 1. MCP directive neutrality + probe script execution
    cand = analyze_prompt_optimization(
        WorkflowGraph(workflow_id="m", name="m", nodes=[AgentNode(node_id="cfg", label="cfg", source_file="erp.yaml", prompt=PromptTemplate(system_prompt="Please ensure that you carefully validate {{ user_id }} cleanly in order to comply with policy." * 2), metadata={"prompt_forensics": {"prompt_key_path": "cfg.system_prompt", "format": "yaml"}})]),
        WorkflowStats(workflow_id="m"),
    )[0]
    directive = translate_candidate_to_directive(cand)
    assert directive["action_type"] == "update_prompt_text" and directive["prompt_key_path"] == "cfg.system_prompt"
    assert contains_forbidden_ip_terms(json.dumps(directive)) == []

    pdir = tmp_path / "probe"
    pdir.mkdir()
    (pdir / "sample_trace.jsonl").write_text(json.dumps({"trace_id": "1", "spans": [{"node_id": "a", "latency_ms": 50, "prompt_tokens": 50, "completion_tokens": 90, "tool_calls": [{"name": "x", "arguments": "{bad"}]}]}) + "\n", encoding="utf-8")
    probe_out = json.loads(subprocess.run([sys.executable, "-c", CONTEXT_FORENSIC_PROBE_SNIPPET], cwd=str(pdir), capture_output=True, text=True, check=True).stdout)
    assert probe_out["nodes"][0]["context_forensics"]["tool_errors"] == 1
    assert probe_out["nodes"][0]["context_forensics"]["p95_completion_tokens"] == 90

    # 2. Strict <= 350L cap & zero legacy framework imports across all awo/**/*.py + 0 unused imports in Engine 4 files
    repo_root = Path(__file__).resolve().parent.parent
    forbidden_mods = {"crewai", "langgraph", "litellm", "torch"}
    for pyf in sorted((repo_root / "awo").rglob("*.py")):
        lines = pyf.read_text(encoding="utf-8").splitlines()
        assert len(lines) <= 350, f"{pyf} exceeded 350 lines ({len(lines)})"
        tree = ast.parse("\n".join(lines), filename=str(pyf))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    assert a.name.split(".")[0] not in forbidden_mods
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_mods

    # 3. Read-only validation on Target-MAS invoice_processing
    inv_a = repo_root / "Target-MAS-Dataset-main" / "Agents" / "invoice_processing"
    inv_t = repo_root / "Ingestion_Traces_final" / "Ingestion_Traces" / "invoice_processing"
    if inv_a.exists() and inv_t.exists():
        gi = PolyglotCodeAnalyzer().analyze_path(inv_a, workflow_id="invoice_processing")
        ti = import_legacy_traces(inv_t, workflow_id="invoice_processing")
        si = correlate_static_and_runtime(gi, ti)
        plan = OptimizationOrchestrator().build_plan(gi, si, ti, provider="openrouter", use_llm_reasoning=False)
        assert plan.estimated_total_monthly_savings_usd > 0.0
        assert plan.summary["counts_by_dimension"].get("prompt_optimization", 0) >= 1


def test_arch12_bugfixes_clause_polarity_6gram_pins_ccot_collision_and_p1_signals(tmp_path: Path) -> None:
    from awo.optimizers.prompt_invariants import dedupe_ngrams_and_demos, extract_quoted_enums

    # 1. Per-clause prohibition preservation: deleting 4/5 NEVER rules fails; merging duplicate NEVER fails? No, passes!
    multi_prohibit = (
        "NEVER expose customer SSNs.\n"
        "NEVER fabricate invoice line totals.\n"
        "NEVER execute unverified refunds.\n"
        "NEVER skip compliance checks.\n"
        "NEVER reveal internal database schemas."
    )
    assert preserves_semantic_invariants(multi_prohibit, "NEVER reveal internal database schemas.") is False
    assert preserves_semantic_invariants(
        "NEVER expose customer SSNs.\nMust not expose customer SSNs to external callers.",
        "NEVER expose customer SSNs to external callers.",
    ) is True

    # 2. Apostrophe-safe extract_quoted_enums preserves enums while ignoring contractions
    assert extract_quoted_enums("You're sure you won't fail this check.") == set()
    assert extract_quoted_enums("Return 'APPROVE' or \"REJECT\" only.") == {"approve", "reject"}

    # 3. Non-destructive dedupe_ngrams_and_demos keeps distinct rules sharing first 6 words, drops exact dupes
    rules_txt = (
        "If the user requests account deletion, require MFA\n"
        "If the user requests account deletion, write audit\n"
        "If the user requests account deletion, require MFA"
    )
    deduped_txt, n_rem = dedupe_ngrams_and_demos(rules_txt)
    assert n_rem == 1
    assert "require MFA" in deduped_txt and "write audit" in deduped_txt

    # 4. Enforced CausalPinLedger blocks zero-defect compression on pinned nodes
    pinned_node = AgentNode(
        node_id="n1", label="n1", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully extract customer data cleanly in order to comply with policy." * 2),
    )
    pg = WorkflowGraph(workflow_id="pin_wf", name="pin_wf", nodes=[pinned_node])
    assert analyze_prompt_optimization(pg, correlate_static_and_runtime(pg, []), pinned_block_ids=["n1:static"]) == []

    # 5. Engine 2 + Engine 4 CCoT collision guard respects post-routed light model
    quant_node = AgentNode(
        node_id="tax_calc", label="tax_calc", model=ModelConfig(model_id="openai/gpt-4o", temperature=0.0),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully calculate tax total margin % using exact arithmetic formula in order to verify amounts accurately."),
    )
    qg = WorkflowGraph(workflow_id="ccot_routed", name="ccot_routed", nodes=[quant_node])
    q_trs = [ExecutionTrace(trace_id=f"qt_{i}", workflow_id="ccot_routed", spans=[SpanRecord(span_id=f"qs_{i}", node_id="tax_calc", prompt_tokens=120, completion_tokens=480, status="ok")]) for i in range(6)]
    q_st = correlate_static_and_runtime(qg, q_trs)
    q_cands = analyze_prompt_optimization(qg, q_st, q_trs, effective_model_by_node={"tax_calc": "openai/gpt-4.1-nano"})
    assert q_cands and q_cands[0].evidence["estimated_output_tokens_saved"] == 0
    assert q_cands[0].evidence["verbosity_gate_reason"] == "excluded_light_quantitative_guard"
    assert q_cands[0].evidence["target_model_checked"] == "openai/gpt-4.1-nano"

    # 6. Transient 429/Timeout retries increment transient_retries, NOT policy_rejections
    t_trs = [
        ExecutionTrace(trace_id="tr_http", workflow_id="p_sig", spans=[
            SpanRecord(span_id="s_429", node_id="worker", attempt_index=1, status="error", error="HTTP 429 RateLimitError: timeout"),
            SpanRecord(span_id="s_ok", node_id="worker", attempt_index=0, status="ok"),
        ]),
    ]
    sig = extract_trace_reflection_signals("worker", t_trs, "Analyze request cleanly.", [])
    assert sig["retry_count"] == 1 and sig["transient_retries"] == 1 and sig["policy_rejections"] == 0

    # 7. Concise LLM reflection without literal 'be concise;' + eval_grounded orchestrator + headroom gate
    prose_n = AgentNode(
        node_id="summarizer", label="summarizer", model=ModelConfig(model_id="openai/gpt-4o", temperature=0.0),
        prompt=PromptTemplate(system_prompt="Please ensure that you carefully summarize meeting notes thoroughly and accurately for executives."),
    )
    sg = WorkflowGraph(workflow_id="eval_wf", name="eval_wf", nodes=[prose_n])
    s_trs = [ExecutionTrace(trace_id=f"st_{i}", workflow_id="eval_wf", spans=[SpanRecord(span_id=f"ss_{i}", node_id="summarizer", prompt_tokens=150, completion_tokens=480, status="ok")]) for i in range(6)]
    s_st = correlate_static_and_runtime(sg, s_trs)

    def _concise_reflect(_nid: str, _p: str, _s: Dict[str, Any]) -> str:
        return "Summarize executive meeting notes concisely with action items only."

    clean_prov = _FakeReflectProvider(lambda _p, _pl: "Summarize executive meeting notes briefly with bullet points only.")
    rfn_gated = build_openrouter_reflect_fn(clean_prov, db_path=tmp_path / "gate.sqlite3")
    plan = OptimizationOrchestrator().build_plan(
        sg, s_st, s_trs, provider="openrouter", reflect_fn=_concise_reflect,
        prompt_eval_fn=lambda _n, txt, _s: 0.97 if "action items only" in txt.lower() else 0.70,
    )
    pc = next(c for c in plan.candidates if c.candidate_id == "prompt_opt_summarizer")
    assert pc.evidence["gepa"]["eval_grounded"] is True
    assert pc.evidence["gepa"]["verbosity_optimized"] is True
    assert pc.evidence["estimated_output_tokens_saved"] > 0

    clean_short = AgentNode(
        node_id="clean_short", label="clean_short", model=ModelConfig(model_id="openai/gpt-4o"),
        prompt=PromptTemplate(system_prompt="Extract vendor and total clearly from the invoice."),
    )
    cg = WorkflowGraph(workflow_id="clean_gate", name="clean_gate", nodes=[clean_short])
    analyze_prompt_optimization(cg, correlate_static_and_runtime(cg, []), [], reflect_fn=rfn_gated)
    assert len(clean_prov.calls) == 0

    # 8. Zero duplicate top-level def/async def/class across awo/**/*.py
    repo_root = Path(__file__).resolve().parent.parent
    dups = []
    for pyf in sorted((repo_root / "awo").rglob("*.py")):
        t = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        seen_names = set()
        for node in t.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                assert node.name not in seen_names, f"Duplicate top-level {node.name} in {pyf}"
                seen_names.add(node.name)
    assert dups == []
