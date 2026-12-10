"""
Phase 2 unit tests: PolyglotCodeAnalyzer (OpenAI/Anthropic/Groq/LangGraph/CrewAI/PydanticAI/TS Vercel),
RuntimeCollector (OTel gen_ai.*, Proxy logs, real legacy Target-MAS traces), and Static+Runtime Correlator (CPM).
"""

from __future__ import annotations

from pathlib import Path

from awo.ingestion import (
    PolyglotCodeAnalyzer,
    correlate_static_and_runtime,
    import_legacy_traces,
    import_proxy_traces,
    ingest_traces,
)


def test_polyglot_analyzer_python_frameworks_and_purity(tmp_path: Path):
    py_wf = tmp_path / "poly_wf"
    py_wf.mkdir()

    (py_wf / "pipeline.py").write_text(
        '''
from openai import OpenAI
from langgraph.graph import StateGraph

client = OpenAI()

def extract_fields(doc):
    r = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Extract invoice fields strictly as JSON."},
            {"role": "user", "content": f"Doc: {doc}"},
        ],
    )
    return {"amount": 100, "vendor": "ACME"}

def validate_policy(extracted):
    amt = extracted["amount"]
    r = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "system", "content": "Audit compliance rules."}, {"role": "user", "content": f"{amt}"}],
    )
    return {"approved": True}

def notify_vendor(payload):
    r = client.chat.completions.create(
        model="llama-3.1-8b-instant",
        messages=[{"role": "user", "content": "Draft notice"}],
    )
    send_email(payload)
    return {"sent": True}

def orchestrate(doc):
    ext = extract_fields(doc)
    val = validate_policy(ext)
    return val

graph = StateGraph(dict)
graph.add_node("extract", extract_fields)
graph.add_node("audit", validate_policy)
graph.add_edge("extract", "audit")
''',
        encoding="utf-8",
    )

    graph = PolyglotCodeAnalyzer().analyze_path(py_wf)
    assert "python" in graph.languages
    assert "openai" in graph.frameworks_detected and "langgraph" in graph.frameworks_detected
    nmap = graph.node_map()
    assert "extract" in nmap
    assert "audit" in nmap
    assert "notify_vendor" in nmap
    assert nmap["audit"].is_validation_gate is True
    assert "amount" in nmap["audit"].input_fields
    assert "amount" in nmap["extract"].output_fields
    assert nmap["notify_vendor"].pure_computation is False
    assert nmap["extract"].pure_computation is True
    assert any(e.source_node == "extract" and e.target_node == "audit" for e in graph.edges)


def test_polyglot_analyzer_crewai_pydanticai_and_typescript(tmp_path: Path):
    proj = tmp_path / "ts_and_agents"
    proj.mkdir()

    (proj / "agents.py").write_text(
        '''
from pydantic_ai import Agent

triage_agent = Agent(model="groq:llama-3.1-8b-instant", instructions="Classify incoming tickets.")
''',
        encoding="utf-8",
    )

    (proj / "workflow.ts").write_text(
        '''
import { generateText } from 'ai';

async function runPipeline(input: string) {
  const summary = await generateText({
    model: 'openai/gpt-4o',
    system: 'Summarize user request cleanly.',
    prompt: input,
  });
  const routed = await generateText({
    model: 'openai/gpt-4o-mini',
    system: 'Assign priority tier.',
    prompt: summary.text,
  });
  return routed;
}
''',
        encoding="utf-8",
    )

    graph = PolyglotCodeAnalyzer().analyze_path(proj)
    assert "python" in graph.languages and "typescript" in graph.languages
    assert "pydantic_ai" in graph.frameworks_detected
    assert "vercel_ai_sdk" in graph.frameworks_detected
    nmap = graph.node_map()
    assert "triage_agent" in nmap
    assert "summary" in nmap and "routed" in nmap
    assert any(e.source_node == "summary" and e.target_node == "routed" for e in graph.edges)


def test_runtime_collectors_otel_proxy_legacy_and_cpm_correlation(tmp_path: Path):
    # 1. OTLP JSON gen_ai.*
    otel_doc = {
        "resourceSpans": [
            {
                "resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "wf_otel"}}]},
                "scopeSpans": [
                    {
                        "spans": [
                            {
                                "traceId": "t1",
                                "spanId": "s1",
                                "name": "extract",
                                "startTimeUnixNano": 1_000_000_000,
                                "endTimeUnixNano": 1_500_000_000,
                                "attributes": [
                                    {"key": "gen_ai.system", "value": {"stringValue": "groq"}},
                                    {"key": "gen_ai.request.model", "value": {"stringValue": "openai/gpt-oss-120b"}},
                                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "200"}},
                                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "50"}},
                                    {"key": "gen_ai.usage.cache_read_input_tokens", "value": {"intValue": "100"}},
                                ],
                            },
                            {
                                "traceId": "t1",
                                "spanId": "s2",
                                "parentSpanId": "s1",
                                "name": "audit",
                                "startTimeUnixNano": 1_500_000_000,
                                "endTimeUnixNano": 2_700_000_000,
                                "attributes": [
                                    {"key": "gen_ai.request.model", "value": {"stringValue": "openai/gpt-oss-120b"}},
                                    {"key": "gen_ai.usage.input_tokens", "value": {"intValue": "400"}},
                                    {"key": "gen_ai.usage.output_tokens", "value": {"intValue": "100"}},
                                ],
                            },
                        ]
                    }
                ],
            }
        ]
    }
    otel_traces = ingest_traces(otel_doc)
    assert len(otel_traces) == 1
    assert otel_traces[0].total_tokens == 750
    assert otel_traces[0].total_latency_ms == 1700.0

    # 2. Proxy JSONL import
    jsonl_p = tmp_path / "proxy.jsonl"
    jsonl_p.write_text('{"trace_id":"px1","node_id":"extract","model":"llama-3.1-8b-instant","prompt_tokens":80,"completion_tokens":20,"latency_ms":120}\n', encoding="utf-8")
    px_traces = import_proxy_traces(jsonl_p)
    assert len(px_traces) == 1 and px_traces[0].total_tokens == 100

    # 3. Correlate code graph with OTel traces + verify CPM
    src_dir = tmp_path / "repo"
    src_dir.mkdir()
    (src_dir / "wf.py").write_text(
        '''
from langgraph.graph import StateGraph
from groq import Groq
client = Groq()

def extract(x):
    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Constant static prefix."},{"role":"user","content":f"{x}"}])

def audit(x):
    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Audit rules"},{"role":"user","content":f"{x}"}])

g = StateGraph(dict)
g.add_node("extract", extract)
g.add_node("audit", audit)
g.add_edge("extract", "audit")
''',
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(src_dir, workflow_id="wf_otel")
    stats = correlate_static_and_runtime(graph, otel_traces)
    assert stats.critical_path_nodes == ["extract", "audit"]
    assert stats.critical_path_latency_ms == 1700.0
    assert stats.node_stats["extract"].prefix_cacheable_ratio == 0.5
    assert stats.node_stats["audit"].cost_share_pct > stats.node_stats["extract"].cost_share_pct

    # 4. Real legacy Target-MAS workflow code + traces analysis (read-only)
    legacy_agents = Path(__file__).resolve().parent.parent / "Target-MAS-Dataset-main" / "Agents" / "recruitment_screening"
    legacy_traces_dir = Path(__file__).resolve().parent.parent / "Ingestion_Traces_final" / "Ingestion_Traces" / "recruitment_screening"
    if legacy_agents.exists() and legacy_traces_dir.exists():
        g_leg = PolyglotCodeAnalyzer().analyze_path(legacy_agents, workflow_id="recruitment_screening")
        t_leg = import_legacy_traces(legacy_traces_dir, workflow_id="recruitment_screening")
        assert len(g_leg.nodes) >= 6
        assert len(t_leg) >= 1
        s_leg = correlate_static_and_runtime(g_leg, t_leg)
        assert s_leg.trace_count == len(t_leg)
        assert len(s_leg.critical_path_nodes) >= 1
