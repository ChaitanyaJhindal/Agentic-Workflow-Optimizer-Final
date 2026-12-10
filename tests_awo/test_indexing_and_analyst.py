"""
Tests for AWO v2.1 universal drop-anything ingestion, SQLite/hybrid indexing,
budget-aware packing, sandboxed Python TraceAnalyst, OpenRouter isolation, and HTTP 402 fast-fail.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import List

import httpx
import pytest

from awo import AWOSettings, AWOOptimizer, create_provider, create_target_agent_provider, optimize_anything
from awo.analyst import TraceAnalyst, validate_ast_safety
from awo.cli import main as cli_main
from awo.evaluation.gate import VerificationGate, build_openrouter_judge_callable
from awo.indexing import (
    HybridSearchIndex,
    TraceIndex,
    dedupe_prompt_group,
    minified_json,
    pack_agent_evidence_card,
    pack_field_profiles,
    pack_json_diff,
)
from awo.ingestion import PolyglotCodeAnalyzer, ingest_traces, synthesize_graph_from_traces
from awo.ir.models import ExecutionTrace, SpanRecord
from awo.mcp import tool_awo_optimize_anything, tool_awo_query_traces, tool_awo_scan_repo
from awo.providers import OpenRouterProvider, ProviderError


def test_drop_anything_unstructured_repo_and_trace_only(tmp_path: Path):
    # 1. Arbitrary unstructured repo (raw HTTP OpenRouter call + YAML + Markdown skill, zero framework manifests)
    repo = tmp_path / "arbitrary_repo"
    (repo / "skills").mkdir(parents=True)
    (repo / "config").mkdir(parents=True)
    (repo / "worker.py").write_text(
        '''
import requests

def triage_ticket(ticket_text: str):
    resp = requests.post(
        "https://openrouter.ai/api/v1/chat/completions",
        json={
            "model": "openai/gpt-oss-120b",
            "messages": [
                {"role": "system", "content": "Please ensure that you carefully extract ticket category and priority JSON."},
                {"role": "user", "content": ticket_text},
            ],
        },
    )
    return resp.json()
''',
        encoding="utf-8",
    )
    (repo / "config" / "prompts.yaml").write_text(
        '''
prompts:
  reviewer:
    role: Security Reviewer
    system_prompt: "You are a strict compliance security reviewer. Validate every payload field before approval."
''',
        encoding="utf-8",
    )
    (repo / "skills" / "escalation_prompt.md").write_text(
        "You are an autonomous escalation specialist. Mandatory rules: check SLA breach thresholds, verify severity tags, and return valid JSON output.",
        encoding="utf-8",
    )

    graph = PolyglotCodeAnalyzer().analyze_path(repo)
    nids = {n.node_id for n in graph.nodes}
    assert "triage_ticket" in nids
    assert any(n.kind == "prompt_template" for n in graph.nodes)
    triage_node = next(n for n in graph.nodes if n.node_id == "triage_ticket")
    assert triage_node.model.provider == "openrouter"

    # 2. Trace-only drop with arbitrary CSV + JSONL field aliases
    trace_dir = tmp_path / "raw_traces"
    trace_dir.mkdir()
    (trace_dir / "events.csv").write_text(
        "run_id,step,llm_model,input_tokens,tokens_out,elapsed_seconds,status\n"
        "r1,planner,openai/gpt-oss-120b,400,120,1.25,ok\n"
        "r1,formatter,openai/gpt-oss-120b,200,40,0.45,ok\n"
        "r2,planner,openai/gpt-oss-120b,410,110,1.35,ok\n"
        "r2,formatter,openai/gpt-oss-120b,210,45,0.40,ok\n",
        encoding="utf-8",
    )
    res_trace_only = AWOOptimizer().optimize(trace_dir, workflow_id="csv_only_wf", include_diffs=False)
    assert ingest_traces(trace_dir / "events.csv")[0].source_format == "generic"
    assert res_trace_only["workflow_id"] == "csv_only_wf"
    assert len(res_trace_only["graph"]["nodes"]) == 2
    assert len(res_trace_only["diagnostics"]["cost_pareto"]) == 2
    assert len(res_trace_only["plan"]["candidates"]) >= 1

    # 3. Direct dict upload + progressive MCP disclosure & CLI commands
    uploaded = optimize_anything(
        {"single_file.py": (repo / "worker.py").read_text(encoding="utf-8")},
        workflow_id="uploaded_wf",
    )
    assert len(uploaded["diffs"]) >= 1

    summary_scan = tool_awo_scan_repo(str(repo), summary_only=True)
    assert "prompt_summary" in summary_scan["nodes"][0]
    assert "system_prompt" not in summary_scan["nodes"][0].get("prompt_summary", {})
    full_scan = tool_awo_scan_repo(str(repo), summary_only=False)
    assert "prompt" in full_scan["nodes"][0]

    assert cli_main(["drop", str(repo), "--diff"]) == 0
    assert cli_main(["query", str(trace_dir), "--recipe", "cost_pareto"]) == 0
    assert "rows" in tool_awo_query_traces(traces_path=str(trace_dir), recipe="latency_bottlenecks")
    assert "plan" in tool_awo_optimize_anything(target_path=str(repo))


def test_trace_index_hybrid_search_and_sandbox_analyst(tmp_path: Path):
    # Synthesize 120 traces with errors, variable latencies, and bloated handoff dicts
    traces: List[ExecutionTrace] = []
    big_doc = "compliance clause " * 180
    for i in range(120):
        is_err = i in (7, 91)
        traces.append(
            ExecutionTrace(
                trace_id=f"tr_{i}",
                workflow_id="idx_wf",
                source_format="generic",
                status="ERROR" if is_err else "SUCCESS",
                total_latency_ms=800.0 + (i % 10) * 120.0,
                prompt_tokens=600 + i,
                completion_tokens=150,
                total_tokens=750 + i,
                total_cost_usd=0.0005 + (i % 7) * 0.0002,
                input_record={"doc": f"group_{i % 6}"},
                spans=[
                    SpanRecord(
                        span_id=f"s1_{i}",
                        node_id="extractor",
                        model_id="openai/gpt-oss-120b",
                        latency_ms=500.0 + (i % 8) * 100.0,
                        prompt_tokens=400,
                        completion_tokens=100,
                        total_tokens=500,
                        cost_usd=0.0003,
                        output_payload={"decision": "REVIEW", "raw_blob": big_doc, "idx": i},
                        status="error" if is_err else "ok",
                        error="JSONDecodeError: truncated" if is_err else None,
                    ),
                    SpanRecord(
                        span_id=f"s2_{i}",
                        node_id="formatter",
                        model_id="openai/gpt-oss-20b",
                        latency_ms=120.0,
                        prompt_tokens=200,
                        completion_tokens=50,
                        total_tokens=250,
                        cost_usd=0.00005,
                        output_payload={"decision": "OK"},
                        status="ok",
                    ),
                ],
            )
        )

    graph = synthesize_graph_from_traces(traces, workflow_id="idx_wf")
    idx = TraceIndex(tmp_path / "trace_idx.sqlite3")
    try:
        counts = idx.index_workflow(graph, traces)
        assert counts["traces"] == 120 and counts["spans"] == 240 and counts["field_stats"] >= 3

        sample_ids = idx.stratified_sample_trace_ids("idx_wf", k=8)
        assert "tr_7" in sample_ids and "tr_91" in sample_ids
        assert len(sample_ids) <= 8

        search = HybridSearchIndex()
        search.build(graph, traces)
        hits = search.query("JSONDecodeError extractor raw_blob", top_k=2)
        assert hits[0]["item_id"] == "extractor"

        analyst = TraceAnalyst(idx, "idx_wf")
        assert analyst.run_recipe("cost_pareto")["rows"][0]["node_id"] == "extractor"
        assert analyst.run_recipe("handoff_bloat")["rows"][0]["field_name"] == "raw_blob"
        assert analyst.run_recipe("error_clusters")["rows"][0]["error_count"] == 2

        # AST sandbox blocks unsafe operations cleanly
        assert validate_ast_safety("import os\nos.system('echo hi')")[0] is False
        assert validate_ast_safety("open('/etc/passwd').read()")[0] is False
        assert validate_ast_safety("x = (1).__class__.__subclasses__()")[0] is False
        assert validate_ast_safety("result_df = df_spans.groupby('node_id')['cost_usd'].sum().reset_index()")[0] is True

        # Mocked OpenRouter LLM Data-Analyst executes Python over ALL 240 spans while receiving ONLY compact schema profile
        seen_prompts: List[str] = []

        def _analyst_handler(req: httpx.Request) -> httpx.Response:
            body = json.loads(req.content.decode("utf-8"))
            seen_prompts.append(minified_json(body["messages"]))
            return httpx.Response(
                200,
                json={
                    "model": "openai/gpt-oss-20b",
                    "choices": [{
                        "message": {
                            "content": (
                                "```python\n"
                                "result_df = df_spans.groupby('node_id', as_index=False).agg(calls=('span_id','count'), cost=('cost_usd','sum'))\n"
                                "result_summary = f'Analyzed {len(df_spans)} spans across {len(result_df)} nodes.'\n"
                                "```"
                            )
                        }
                    }],
                    "usage": {"prompt_tokens": 220, "completion_tokens": 45, "total_tokens": 265, "cost": 0.00003},
                },
            )

        settings = AWOSettings(llm_provider="openrouter", openrouter_api_key="sk-or-v1-mocktestkey1234567890")
        prov = OpenRouterProvider(settings=settings, transport=httpx.MockTransport(_analyst_handler))
        ans = asyncio.run(analyst.ask("Compare total cost by node grouped across models", provider=prov))
        asyncio.run(prov.aclose())

        assert ans["mode"] == "sandbox_python_analyst"
        assert len(ans["result_rows"]) == 2
        assert "240 spans" in ans["summary_markdown"]
        assert len(seen_prompts[0]) < 2400  # Schema profile only, NEVER raw 120 traces!
        assert "compliance clause" not in seen_prompts[0]
    finally:
        idx.close()


def test_budget_packers_cut_tokens_dramatically():
    # 1. Nested dict/list payload leak fix in field profiler
    nested_blob = {
        "paragraphs": [{"id": i, "text": "Legal obligation clause number " + str(i) + " " * 20} for i in range(40)],
        "metadata": {"trace": "x" * 2000},
    }
    raw_size = len(json.dumps({"required_id": "DOC-1", "huge_nested": nested_blob}))
    profiles = pack_field_profiles({"huge_nested": [nested_blob]}, field_names=["huge_nested"])
    packed_size = len(minified_json(profiles))
    assert packed_size < raw_size * 0.25

    # 2. Diff-only packing skips identical fields on pairwise evaluation
    base = {f"unchanged_field_{i}": f"Standard boiler text value number {i}" * 3 for i in range(25)}
    base["decision"] = "APPROVE"
    opt = dict(base)
    opt["notes"] = "Slightly shorter phrasing"
    raw_pair_len = len(json.dumps(base)) + len(json.dumps(opt))
    diff = pack_json_diff(base, opt, max_chars=2400)
    assert diff["unchanged_key_count"] == 26
    assert diff["changed_count"] == 0 and "notes" in diff["added_keys"]
    assert len(minified_json(diff)) < raw_pair_len * 0.20

    # 3. Cross-agent shared boilerplate deduplication
    boilerplate = "Return strictly valid JSON only with zero markdown fences and enforce all audit guardrails."
    specs = [
        {
            "agent_id": f"agent_{i}",
            "role": f"Role {i}",
            "goal": f"Perform step {i} accurately",
            "backstory": "Repeated boilerplate backstory line",
            "prompt_text": f"{boilerplate}\nTask specific step {i} instructions.",
            "tasks": [{"task_name": f"t{i}", "description": f"Perform step {i} instructions"}],
        }
        for i in range(4)
    ]
    deduped = dedupe_prompt_group(specs)
    assert boilerplate in deduped["shared_instructions"]
    assert len(minified_json(deduped)) < len(json.dumps(specs, indent=2)) * 0.65

    # 4. Compact agent evidence card removes raw sample output dumps
    card = pack_agent_evidence_card(
        "agent_a",
        {"role": "Extractor", "goal": "Extract invoice totals cleanly", "tasks": [{"task_name": "t1", "description": "Extract invoice totals cleanly"}]},
        prompt_text="Extract invoice totals cleanly from input text.",
        execution_evidence={"sample_outputs": {"total": 100.5, "currency": "USD", "raw": "X" * 3000}},
    )
    assert len(minified_json(card)) < 900
    assert "raw" in card["trace_shape"]["output_schema"]


def test_openrouter_provider_isolation_and_http_402_fast_fail(monkeypatch):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    settings = AWOSettings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-v1-secret-test-key-abcdef123456",
        explicit_groq_keys=["gsk_target_dataset_key_abcdef123456"],
    )
    # Optimizer provider uses OpenRouter; target agent provider uses Groq pool strictly
    opt_prov = create_provider(settings)
    target_prov = create_target_agent_provider(settings)
    asyncio.run(opt_prov.aclose())
    asyncio.run(target_prov.aclose())
    assert opt_prov.provider_name == "openrouter"
    assert target_prov.provider_name == "groq"
    assert "abcdef123456" not in json.dumps(settings.masked_summary())

    # HTTP 402 fast-fails in exactly 1 call (never retries credit exhaustion)
    calls = {"n": 0}

    def _fail_402(req: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(402, json={"error": "Insufficient credits for sk-or-v1-secret-test-key-abcdef123456"})

    or_402 = OpenRouterProvider(settings=settings, transport=httpx.MockTransport(_fail_402), max_retries=4)

    async def _run_402():
        from awo.providers import LLMRequest
        try:
            await or_402.complete(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
        finally:
            await or_402.aclose()

    with pytest.raises(ProviderError) as exc_info:
        asyncio.run(_run_402())
    assert calls["n"] == 1
    assert "abcdef123456" not in str(exc_info.value)

    # Target-MAS OptimizerLLMClient routes to OpenRouter fast/reasoning models & keeps dataset Agents/runner isolated
    tmas_root = Path(__file__).resolve().parent.parent / "Target-MAS-Dataset-main"
    if str(tmas_root) not in sys.path:
        sys.path.insert(0, str(tmas_root))
    from optimization_agent.llm_client import OptimizerLLMClient

    c = OptimizerLLMClient(task_type="validator_classification", api_key="sk-or-v1-test1234567890", settings=settings)
    assert c.provider_name == "openrouter"
    assert c.model == settings.openrouter_fast_model
    assert "sk-or-v1-test" not in c.allocated_key_masked

    # Grey-zone OpenRouter judge helper skips identical pairs (`0` LLM calls) and invokes on grey-zone diff
    judge_calls = {"n": 0}

    def _grey_handler(req: httpx.Request) -> httpx.Response:
        judge_calls["n"] += 1
        if str(req.url).endswith("/systemone"):
            return httpx.Response(200, json={"answers": {"is_equivalent": {"probabilities": {"true": 0.96}}}})
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"equivalent":true,"winner":"tie","score":0.9}'}}]})

    grey_prov = OpenRouterProvider(settings=settings, transport=httpx.MockTransport(_grey_handler))
    judge_fn = build_openrouter_judge_callable(grey_prov)
    from awo.sandbox.shadow_runner import ShadowSamplePair
    gate = VerificationGate()
    rep = gate.evaluate(
        "wf_grey",
        ["c1"],
        [ShadowSamplePair(sample_id="s1", node_id="n1", baseline_output={"decision": "OK"}, optimized_output={"decision": "OK"})],
        judge_callable=judge_fn,
        grey_zone_only=True,
    )
    asyncio.run(grey_prov.aclose())
    assert rep.passed is True and judge_calls["n"] == 0
