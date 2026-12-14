"""Comprehensive Stage 3 verification suite for Engine 7 (Universal Deep Context-Bloat & Control-Flow Optimizer)."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from awo.analyst.trace_analyst import TraceAnalyst
from awo.indexing.trace_index import TraceIndex
from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ir.context_models import DeepContextAuditReport
from awo.ir.models import ExecutionTrace, SpanRecord
from awo.mcp.context_probes import CONTEXT_FORENSIC_PROBE_SNIPPET
from awo.mcp.directive_builder import contains_forbidden_ip_terms
from awo.mcp.loop_engine import InstructorLoopEngine
from awo.optimizers.context_bloat import (
    DeepContextBloatEngine,
    analyze_context_bloat,
    verify_context_candidates_counterfactually,
)
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.providers.base import LLMRequest, LLMResponse, UsageMetrics
from awo.reports.context_audit import render_context_audit_markdown
from awo.sandbox.shadow_runner import ShadowSamplePair


class _MockHybridProvider:
    provider_name = "gemini"

    def __init__(self) -> None:
        self.jev_calls = 0
        self.complete_calls = 0
        self.card_lengths: list[int] = []

    async def call_jev(self, state, questions, **kwargs):
        self.jev_calls += 1
        raw = json.dumps(state)
        self.card_lengths.append(len(raw))
        assert len(raw) <= 2400
        qname = next(iter(questions.keys()))
        return {"answers": {qname: {"probabilities": {"true": 0.91}, "confidence": 0.91}}}

    async def complete(self, request: LLMRequest) -> LLMResponse:
        self.complete_calls += 1
        usr = str(request.messages[-1]["content"])
        self.card_lengths.append(len(usr))
        assert len(usr) <= 2400
        return LLMResponse(
            content=json.dumps({"actions": [{"prescription_id": "ctx_prefix_sabotage_planner", "action": "Move dynamic timestamp to user tail"}]}),
            model="gemini-2.5-flash",
            provider="gemini",
            usage=UsageMetrics(prompt_tokens=120, completion_tokens=30, total_tokens=150),
        )


def _long_static_block() -> str:
    return "\n".join(
        f"Policy clause {i}: Always verify record consistency, audit tax brackets, and output valid schema fields accurately."
        for i in range(42)
    )


def test_archetype1_langgraph_multi_turn_prefix_dead_compactor_retry_and_guards(tmp_path: Path):
    """Archetype 1: Multi-turn graph with KV sabotage, unsorted tools, dead compactor, cyclic retry, blind validator & guards."""
    code = """from pydantic import BaseModel, model_validator
from typing import Literal
import datetime

class OrderSchema(BaseModel):
    status: Literal["approved", "rejected"]
    amount: float

    @model_validator(mode="after")
    def check_positive(self):
        return self

MAX_TURNS = 6
TRIGGER_TOKENS = 4000

def ingest_step(state):
    return {"doc": state["user_input"]}

def planner(state, client):
    ts = datetime.datetime.now().isoformat()
    sys_msg = f"Request at {ts}\\n" + "Always classify status as approved or rejected accurately. MUST return JSON with status and amount. " * 20
    return client.chat.completions.create(model="gpt-4o", messages=[{"role": "system", "content": sys_msg}])

def validator(state):
    res = state.get("draft_status", "")
    bad_phrases = ["sorry", "unable", "cannot"]
    if res in bad_phrases:
        return "retry_ingest"
    return "ok"
"""
    (tmp_path / "app.py").write_text(
        code
        + "\nworkflow.add_node('ingest', ingest_step)\nworkflow.add_node('planner', planner)\nworkflow.add_node('validator', validator)\n"
        + "workflow.add_edge('ingest', 'planner')\nworkflow.add_edge('planner', 'validator')\nworkflow.add_conditional_edges('validator', validator, {'retry_ingest': 'ingest', 'ok': 'END'})\n",
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(tmp_path, workflow_id="multi_arch1")

    static_blk = _long_static_block()
    unused_tools = [
        {"type": "function", "function": {"name": f"unused_erp_tool_{i}", "description": " ".join([f"metadata_{j}_{i}" for j in range(45)])}}
        for i in range(8)
    ]
    traces = []
    for t_idx in range(3):
        tools_order = list(unused_tools) if t_idx % 2 == 0 else list(reversed(unused_tools))
        spans = [
            SpanRecord(span_id=f"sp_{t_idx}_0", node_id="ingest", prompt_tokens=150, completion_tokens=30, prompt_text="ingest"),
            SpanRecord(
                span_id=f"sp_{t_idx}_1",
                node_id="planner",
                session_id="sess_1",
                turn_index=t_idx + 1,
                attempt_index=t_idx if t_idx > 0 else 0,
                prompt_tokens=1800 + t_idx * 450,
                completion_tokens=40,
                cache_control_wired=False,
                cached_tokens=0,
                tool_schemas=tools_order,
                messages=[
                    {"role": "system", "content": f"TS=2026-12-{10+t_idx}T00:{t_idx}Z\n{static_blk}\nMUST return status as approved or rejected and amount as JSON."},
                    {"role": "assistant", "content": "Checking records " + json.dumps({"dump": ["x" * 120, "y" * 120]})},
                    {"role": "user", "content": "Process item"},
                ],
                output_payload={"status": "approved", "amount": 50.0},
                status="error" if t_idx == 1 else "ok",
            ),
            SpanRecord(span_id=f"sp_{t_idx}_2", node_id="validator", prompt_tokens=140, completion_tokens=20, prompt_text="val", output_payload={"ok": True}),
        ]
        # Make retry attempt_index=1 identical to attempt 0 on a second trace for idempotent retry detection
        traces.append(ExecutionTrace(trace_id=f"tr_{t_idx}", workflow_id="multi_arch1", session_id="sess_1", turn_index=t_idx + 1, spans=spans))

    traces.append(
        ExecutionTrace(
            trace_id="tr_idem",
            workflow_id="multi_arch1",
            spans=[
                SpanRecord(span_id="si_0", node_id="ingest", prompt_tokens=150, prompt_text="same"),
                SpanRecord(span_id="si_1", node_id="planner", prompt_tokens=900, attempt_index=0, prompt_text="same_in", output_payload={"err": "fail"}, status="error", error="bad"),
                SpanRecord(span_id="si_2", node_id="planner", prompt_tokens=900, attempt_index=1, prompt_text="same_in", output_payload={"err": "fail"}, status="error", error="bad"),
                SpanRecord(span_id="si_3", node_id="validator", prompt_tokens=150, prompt_text="val"),
            ],
        )
    )

    stats = correlate_static_and_runtime(graph, traces)
    mock_prov = _MockHybridProvider()
    cands, report = analyze_context_bloat(graph, stats, traces, provider="gemini", llm_provider=mock_prov, max_passes=3)

    assert report.fingerprint.is_multi_turn is True
    assert report.fingerprint.has_retry_cycles is True
    assert report.fingerprint.has_code_guards is True
    assert report.prefix_findings, "Expected Lens 1 prefix finding"
    assert report.dead_context_findings, "Expected Lens 2 dead context findings for unused tools"
    assert report.turn_decay_findings, "Expected Lens 3 turn decay finding"
    assert report.turn_decay_findings[0].dead_compactor_detected is True
    assert report.retry_findings, "Expected Lens 4 cyclic retry finding"
    assert any(rf.blind_validator_node == "validator" for rf in report.retry_findings)
    assert any(rf.idempotent_repeat_count >= 1 for rf in report.retry_findings)
    assert report.rule_verdicts and any(v.verdict == "REDUNDANT_WITH_CODE" for v in report.rule_verdicts)
    assert mock_prov.jev_calls >= 1
    assert all(cl <= 2400 for cl in mock_prov.card_lengths)
    assert report.idempotent_remaining_findings == 0

    # Verify offline deterministic fallback
    cands_off, rep_off = analyze_context_bloat(graph, stats, traces, use_llm_reasoning=False, max_passes=2)
    assert len(cands_off) > 0 and rep_off.llm_reasoning_used is False

    # Verify SQLite context index + zero-token recipes
    idx = TraceIndex(":memory:")
    idx.index_workflow(graph, traces)
    analyst = TraceAnalyst(idx, "multi_arch1")
    for rname in ("context_bucket_attribution", "prefix_cache_audit", "turn_decay_audit", "retry_blast_radius"):
        res = analyst.run_recipe(rname)
        assert res["mode"] == "zero_token_recipe"
    idx.close()

    md = render_context_audit_markdown(report)
    assert "## 1. Executive Context-Budget Summary" in md
    assert "## 8. Gate-Verified Action Roadmap" in md


def test_archetype2_single_turn_branch_kitchen_sink_and_break_even(tmp_path: Path):
    """Archetype 2: Single-turn skips turn_decay_audit; Lens 5 catches kitchen-sink branch section + cache break-even guard."""
    (tmp_path / "router.py").write_text(
        "def classify(q, client):\n    return client.chat.completions.create(model='gpt-4o', messages=[{'role':'system','content':'Route request cleanly.'}])\n",
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(tmp_path, workflow_id="branch_wf")
    db_sec = "### Schema Reference\n" + " ".join(f"table_col_metric_{i}" for i in range(180))
    rag_sec = "### Document Evidence\n" + " ".join(f"compliance_article_{i}" for i in range(180))
    traces = [
        ExecutionTrace(
            trace_id="tb_1", workflow_id="branch_wf", branch_label="greeting",
            spans=[SpanRecord(span_id="sb1", node_id="classify", branch_label="greeting", prompt_tokens=600, messages=[{"role": "system", "content": "Route"}, {"role": "user", "content": f"{db_sec}\n\n{rag_sec}\nHi!"}], output_payload={"reply": "hello"})],
        ),
        ExecutionTrace(
            trace_id="tb_2", workflow_id="branch_wf", branch_label="analytics",
            spans=[SpanRecord(span_id="sb2", node_id="classify", branch_label="analytics", prompt_tokens=600, messages=[{"role": "system", "content": "Route"}, {"role": "user", "content": f"{db_sec}\n\n{rag_sec}\nCheck table_col_metric_10"}], output_payload={"sql": "SELECT table_col_metric_10", "citation": "compliance_article_5"})],
        ),
    ]
    stats = correlate_static_and_runtime(graph, traces)
    _, rep = analyze_context_bloat(graph, stats, traces, use_llm_reasoning=False)
    assert "turn_decay_audit" in rep.fingerprint.skipped_lenses
    assert rep.fingerprint.has_branching_router is True
    assert rep.branch_findings and any("greeting" in bf.zero_util_branches for bf in rep.branch_findings)


def test_archetype3_react_noise_cross_turn_leak_and_error_preservation(tmp_path: Path):
    """Archetype 3: ReAct loop with HTML/JSON bloat & cross-turn leak triggers masking while preserving error signals."""
    (tmp_path / "react.py").write_text(
        "def act(obs, client):\n    return client.chat.completions.create(model='gpt-4o', messages=[{'role':'system','content':'Act carefully.'}])\n",
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(tmp_path, workflow_id="react_wf")
    noisy = "<div><pre>" + json.dumps({"rows": [{"id": f"INV-{i}", "desc": "item detail text " * 6} for i in range(25)]}) + "</pre></div>"
    traces = [
        ExecutionTrace(
            trace_id="tr_r1", workflow_id="react_wf", session_id="s_react", turn_index=1,
            spans=[SpanRecord(span_id="sr1", node_id="act", session_id="s_react", turn_index=1, prompt_tokens=1100, messages=[{"role": "user", "content": "Check account"}, {"role": "assistant", "content": noisy}, {"role": "tool", "content": noisy}], output_payload={"note": "saw INV-9910"})],
        ),
        ExecutionTrace(
            trace_id="tr_r2", workflow_id="react_wf", session_id="s_react", turn_index=2,
            spans=[SpanRecord(span_id="sr2", node_id="act", session_id="s_react", turn_index=2, prompt_tokens=2100, messages=[{"role": "user", "content": "Next step"}, {"role": "tool", "content": noisy}], tool_calls=[{"name": "lookup", "args": {"target": "INV-9910"}}], output_payload={"done": True})],
        ),
    ]
    stats = correlate_static_and_runtime(graph, traces)
    _, rep = analyze_context_bloat(graph, stats, traces, use_llm_reasoning=False)
    assert rep.turn_decay_findings
    tf = rep.turn_decay_findings[0]
    assert tf.structural_noise_ratio >= 0.30
    assert tf.cross_turn_leaks and any("INV-9910" in str(x) for x in tf.cross_turn_leaks)
    assert tf.preserves_error_signals is True


def test_archetype4_typescript_vercel_zod_and_counterfactual_pin_ledger(tmp_path: Path):
    """Archetype 4: TS Vercel AI SDK + Zod guards + Layer C counterfactual auto-revert pinning."""
    (tmp_path / "agent.ts").write_text(
        "import { generateText } from 'ai';\n"
        "const VerdictSchema = z.object({ verdict: z.enum(['pass', 'fail']), score: z.number() });\n"
        "export async function runJudge(reqId: string) {\n"
        "  try {\n"
        "    return await generateText({ model: 'gpt-4o', system: `ID=${reqId} " + ("MUST return pass or fail verdict as JSON schema. " * 15) + "` });\n"
        "  } catch (e) { return JSON.parse('{}'); }\n"
        "}\n",
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(tmp_path, workflow_id="ts_wf")
    traces = [
        ExecutionTrace(trace_id="tt1", workflow_id="ts_wf", spans=[SpanRecord(span_id="ts1", node_id="runJudge", prompt_tokens=700, prompt_text="ID=1 " + ("MUST return pass or fail " * 15))]),
        ExecutionTrace(trace_id="tt2", workflow_id="ts_wf", spans=[SpanRecord(span_id="ts2", node_id="runJudge", prompt_tokens=700, prompt_text="ID=2 " + ("MUST return pass or fail " * 15))]),
    ]
    stats = correlate_static_and_runtime(graph, traces)
    cands, rep = DeepContextBloatEngine().analyze(graph, stats, traces, use_llm_reasoning=False)
    assert rep.fingerprint.has_code_guards is True
    assert rep.rule_verdicts

    # Simulate Tier-1 decision flip on first candidate -> must auto-revert and pin into causal_pin_ledger
    target_c = cands[0]
    accepted, pins = verify_context_candidates_counterfactually(
        "ts_wf",
        cands,
        {target_c.candidate_id: [ShadowSamplePair(sample_id="s1", node_id="runJudge", baseline_output={"decision": "APPROVE"}, optimized_output={"decision": "REJECT"})]},
        rep,
    )
    assert target_c not in accepted
    assert pins and rep.causal_pin_ledger


def test_orchestrator_conflict_free_and_mcp_ip_compliance(tmp_path: Path):
    """Verify Orchestrator prevents double counting and MCP directives leak 0 FORBIDDEN_IP_TERMS."""
    (tmp_path / "pipe.py").write_text(
        "def step_a(x, client):\n"
        "    return client.chat.completions.create(model='gpt-4o', messages=[{'role':'system','content':'Today is {today}. " + ("Always parse amount accurately. " * 250) + "'}])\n",
        encoding="utf-8",
    )
    graph = PolyglotCodeAnalyzer().analyze_path(tmp_path, workflow_id="orch_wf")
    traces = [
        ExecutionTrace(trace_id="o1", workflow_id="orch_wf", spans=[SpanRecord(span_id="so1", node_id="step_a", prompt_tokens=1500, prompt_text="Today is Mon\n" + ("policy line clause details " * 300))]),
        ExecutionTrace(trace_id="o2", workflow_id="orch_wf", spans=[SpanRecord(span_id="so2", node_id="step_a", prompt_tokens=1500, prompt_text="Today is Tue\n" + ("policy line clause details " * 300))]),
    ]
    stats = correlate_static_and_runtime(graph, traces)
    plan = OptimizationOrchestrator().build_plan(graph, stats, traces, provider="openrouter", use_llm_reasoning=False)
    assert plan.context_audit is not None
    assert any(cf.get("conflict_type") == "prefix_overlap" for cf in plan.conflicts)

    # MCP loop IP check & local probe execution
    eng = InstructorLoopEngine(db_path=tmp_path / "loop.sqlite")
    d1 = eng.begin_session(workflow_name="orch_wf")
    assert not contains_forbidden_ip_terms(json.dumps(d1))
    d2 = eng.submit_observation(
        session_id=d1["session_id"], step_token=d1["step_token"], phase=d1["phase"],
        observation={"languages": ["python"], "frameworks_detected": ["openai"], "source_files": ["pipe.py"], "agents": [{"node_id": "step_a", "label": "step_a", "system_prompt": graph.nodes[0].prompt.system_prompt}], "edges": []},
    )
    assert not contains_forbidden_ip_terms(json.dumps(d2))

    # Execute CONTEXT_FORENSIC_PROBE_SNIPPET against a temp trace dir and verify compact neutral output
    t_dir = tmp_path / "traces"
    t_dir.mkdir()
    (t_dir / "sample_trace.jsonl").write_text(json.dumps({"trace_id": "t1", "node_id": "step_a", "prompt_tokens": 500, "completion_tokens": 50, "prompt_text": "hello " * 30}) + "\n", encoding="utf-8")
    proc = subprocess.run([sys.executable, "-c", CONTEXT_FORENSIC_PROBE_SNIPPET], cwd=str(t_dir), capture_output=True, text=True, check=True)
    probe_out = json.loads(proc.stdout)
    assert probe_out["telemetry_source"] == "aggregated_by_script"
    assert not contains_forbidden_ip_terms(proc.stdout)


def test_b_invariants_line_caps_unused_imports_and_isolation():
    """Verify BRAIN.md invariants across awo/: <=350L, 0 unused imports, 0 legacy frameworks, 0 Target-MAS isolation leaks."""
    awo_root = Path("awo")
    oversized = []
    unused = []
    legacy = []
    banned_fw = {"crewai", "langgraph", "litellm", "torch"}

    for pyf in sorted(awo_root.rglob("*.py")):
        txt = pyf.read_text(encoding="utf-8")
        lines = txt.splitlines()
        if len(lines) > 350:
            oversized.append((str(pyf), len(lines)))
        tree = ast.parse(txt, filename=str(pyf))
        used_names: set[str] = set()
        exported_all: set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.Name):
                used_names.add(n.id)
            elif isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name):
                used_names.add(n.value.id)
            elif isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "__all__" for t in n.targets):
                if isinstance(n.value, (ast.List, ast.Tuple)):
                    exported_all.update(e.value for e in n.value.elts if isinstance(e, ast.Constant) and isinstance(e.value, str))
        if pyf.name == "__init__.py":
            continue
        for n in tree.body:
            if isinstance(n, ast.Import):
                for a in n.names:
                    root = a.name.split(".")[0]
                    if root in banned_fw:
                        legacy.append((str(pyf), root))
                    as_name = a.asname or root
                    if as_name not in used_names and as_name not in exported_all:
                        unused.append((str(pyf), as_name))
            elif isinstance(n, ast.ImportFrom):
                if n.module and n.module.split(".")[0] in banned_fw:
                    legacy.append((str(pyf), n.module))
                if n.module == "__future__":
                    continue
                for a in n.names:
                    as_name = a.asname or a.name
                    if as_name != "*" and as_name not in used_names and as_name not in exported_all:
                        unused.append((str(pyf), as_name))

    assert not oversized, f"Files exceeding 350L: {oversized}"
    assert not unused, f"Unused top-level imports: {unused}"
    assert not legacy, f"Legacy framework imports in awo/: {legacy}"

    # Verify strict isolation in Target-MAS-Dataset-main/Agents, common, runner.py
    for sub_dir in (Path("Target-MAS-Dataset-main/Agents"), Path("Target-MAS-Dataset-main/common")):
        for pyf in sub_dir.rglob("*.py"):
            content = pyf.read_text(encoding="utf-8", errors="replace")
            assert "OPENROUTER_API_KEY" not in content and "GEMINI_API_KEY" not in content, f"Isolation leak in {pyf}"
    runner_txt = Path("Target-MAS-Dataset-main/optimization_agent/sandbox/runtime/runner.py").read_text(encoding="utf-8", errors="replace")
    assert "OPENROUTER_API_KEY" not in runner_txt and "GEMINI_API_KEY" not in runner_txt
