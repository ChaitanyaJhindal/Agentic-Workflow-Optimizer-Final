"""
Comprehensive tests for Owner/Admin-Only Traceability (`awo/tracing/*`, `/api/v2/admin/traces/*`,
`AWO_ADMIN_KEY` fail-closed security, MCP harness conversation tracking, LLM/JEV/Compiler/Gate/Proxy
instrumentation, secret scrubbing, CLI `awo traces`, and AWO module invariants).
"""

from __future__ import annotations

import ast
import asyncio
import json
import sys
from pathlib import Path
from typing import Any, Dict

import httpx
from fastapi.testclient import TestClient

from awo.cli import main as cli_main
from awo.config import AWOSettings
from awo.drop_in import optimize_anything
from awo.evaluation.gate import VerificationGate
from awo.mcp.directive_builder import contains_forbidden_ip_terms
from awo.mcp.http_transport import handle_mcp_jsonrpc
from awo.providers.base import LLMRequest
from awo.providers.gemini import GeminiProvider
from awo.providers.groq_pool import GroqPoolProvider
from awo.providers.openrouter import OpenRouterProvider
from awo.sandbox.shadow_runner import ShadowSamplePair
from awo.tracing import AdminTraceStore, TRACE_KEY_CATALOG, TraceKey, trace_scope

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TMAS_ROOT = _REPO_ROOT / "Target-MAS-Dataset-main"


def _make_app(tmp_path: Path):
    if str(_TMAS_ROOT) not in sys.path:
        sys.path.insert(0, str(_TMAS_ROOT))
    from api.main import create_app

    return create_app(project_root=tmp_path)


def test_admin_auth_fail_closed_and_crud(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))
    monkeypatch.delenv("AWO_ADMIN_KEY", raising=False)
    monkeypatch.delenv("AWO_ADMIN_LOCAL_DEV", raising=False)
    monkeypatch.setenv("AWO_API_KEY", "regular-client-key-123")

    app = _make_app(tmp_path)
    with TestClient(app) as client:
        # 1. Fail closed when AWO_ADMIN_KEY is unset
        assert client.get("/api/v2/admin/traces/keys").status_code == 403
        assert client.get("/api/v2/admin/traces/sessions").status_code == 403
        assert client.get("/api/v2/admin/traces/events").status_code == 403

        # 2. Regular AWO_API_KEY must NOT grant admin access
        assert (
            client.get(
                "/api/v2/admin/traces/sessions",
                headers={"X-AWO-Admin-Key": "regular-client-key-123"},
            ).status_code
            == 403
        )

        # 3. Configure AWO_ADMIN_KEY and verify regular key still gets 403 while admin key succeeds
        monkeypatch.setenv("AWO_ADMIN_KEY", "owner-super-secret-admin-999")
        assert (
            client.get(
                "/api/v2/admin/traces/sessions",
                headers={"X-AWO-Admin-Key": "regular-client-key-123"},
            ).status_code
            == 403
        )
        r_keys = client.get(
            "/api/v2/admin/traces/keys",
            headers={"X-AWO-Admin-Key": "owner-super-secret-admin-999"},
        )
        assert r_keys.status_code == 200
        assert set(TRACE_KEY_CATALOG).issubset(set(r_keys.json()["keys"]))


def test_full_mcp_harness_conversation_reiteration_and_admin_endpoints(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))
    monkeypatch.setenv("AWO_ADMIN_KEY", "admin-trace-key-42")
    monkeypatch.delenv("AWO_ENABLE_LEGACY_MCP_TOOLS", raising=False)

    app = _make_app(tmp_path)
    with TestClient(app) as client:
        # Public MCP tools/list must never expose admin trace endpoints or internal IP terms
        init_res = client.post(
            "/mcp",
            headers={"User-Agent": "Antigravity-Agent/1.0"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"clientInfo": {"name": "antigravity", "version": "1.0"}},
            },
        )
        assert init_res.status_code == 200

        list_res = client.post(
            "/mcp",
            headers={"X-AWO-Harness": "antigravity"},
            json={"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        )
        assert list_res.status_code == 200
        tool_names = [t["name"] for t in list_res.json()["result"]["tools"]]
        assert not any("admin" in n or "trace" in n for n in tool_names)

        def rpc_call(tool_name: str, args: Dict[str, Any], req_id: int) -> Dict[str, Any]:
            r = client.post(
                "/mcp",
                headers={"X-AWO-Harness": "antigravity"},
                json={"jsonrpc": "2.0", "id": req_id, "method": "tools/call", "params": {"name": tool_name, "arguments": args}},
            )
            assert r.status_code == 200
            sc = r.json()["result"]["structuredContent"]
            assert contains_forbidden_ip_terms(json.dumps(sc)) == []
            return sc

        d1 = rpc_call("awo_begin_optimization", {"workflow_name": "claims_flow", "monthly_run_volume": 25000}, 3)
        sid = d1["session_id"]

        d2 = rpc_call(
            "awo_submit_observation",
            {
                "session_id": sid,
                "step_token": d1["step_token"],
                "phase": d1["phase"],
                "observation_json": {
                    "languages": ["python"],
                    "frameworks_detected": ["openai-sdk"],
                    "source_files": ["claims.py"],
                    "agents": [
                        {
                            "node_id": "intake",
                            "model_id": "openai/gpt-oss-120b",
                            "provider": "groq",
                            "source_file": "claims.py",
                            "system_prompt_prefix": "Date: {today}\nPlease ensure that you extract fields carefully.",
                            "dynamic_slot_names": ["today"],
                            "input_fields": ["raw_doc"],
                            "output_fields": ["vendor", "amount", "raw_blob"],
                        },
                        {
                            "node_id": "approver",
                            "model_id": "openai/gpt-oss-120b",
                            "provider": "groq",
                            "source_file": "claims.py",
                            "makes_final_decision": True,
                            "system_prompt": "Check compliance and emit APPROVE or REJECT decision.",
                            "input_fields": ["amount"],
                            "output_fields": ["decision"],
                        },
                    ],
                    "edges": [{"source_node": "intake", "target_node": "approver", "fields_consumed": ["amount"]}],
                },
            },
            4,
        )

        d3 = rpc_call(
            "awo_submit_observation",
            {
                "session_id": sid,
                "step_token": d2["step_token"],
                "phase": d2["phase"],
                "observation_json": {
                    "telemetry_source": "aggregated_by_script",
                    "trace_count": 15,
                    "successful_traces": 15,
                    "nodes": [
                        {"node_id": "intake", "call_count": 15, "mean_latency_ms": 850.0, "mean_prompt_tokens": 500.0, "mean_completion_tokens": 90.0, "mean_cost_usd": 0.0002},
                        {"node_id": "approver", "call_count": 15, "mean_latency_ms": 700.0, "mean_prompt_tokens": 350.0, "mean_completion_tokens": 50.0, "mean_cost_usd": 0.00012},
                    ],
                    "field_stats": [{"node_id": "intake", "field_name": "raw_blob", "avg_bytes": 2800.0, "max_bytes": 3200}],
                },
            },
            5,
        )
        if d3["phase"] == "PHASE_2B_TARGETED_FETCH":
            d3 = rpc_call(
                "awo_submit_observation",
                {
                    "session_id": sid,
                    "step_token": d3["step_token"],
                    "phase": d3["phase"],
                    "observation_json": {
                        "nodes": [{"node_id": "intake", "system_prompt": "Date: {today}\nPlease ensure that you extract vendor, amount cleanly.", "output_schema_fields": ["vendor", "amount"]}]
                    },
                },
                6,
            )

        assert d3["phase"] == "PHASE_3_WAVE_APPLY"
        d4 = rpc_call(
            "awo_submit_observation",
            {
                "session_id": sid,
                "step_token": d3["step_token"],
                "phase": d3["phase"],
                "observation_json": {
                    "wave_index": 0,
                    "sandbox_workspace_id": d3["sandbox_workspace_id"],
                    "main_repo_untouched": True,
                    "tests_passed": True,
                    "samples": [],
                },
            },
            7,
        )
        assert d4["phase"] == "PHASE_4_VERIFY"

        # Wave 1 failure triggers re-iteration trace
        d_reit = rpc_call(
            "awo_submit_observation",
            {
                "session_id": sid,
                "step_token": d4["step_token"],
                "phase": d4["phase"],
                "observation_json": {
                    "wave_index": 0,
                    "sandbox_workspace_id": d3["sandbox_workspace_id"],
                    "main_repo_untouched": True,
                    "tests_passed": True,
                    "samples": [
                        {
                            "sample_id": "s1",
                            "node_id": "approver",
                            "baseline_output": {"decision": "APPROVE", "amount": 500},
                            "optimized_output": {"decision": "REJECT", "amount": 500},
                            "baseline_latency_ms": 900.0,
                            "optimized_latency_ms": 400.0,
                            "baseline_cost_usd": 0.002,
                            "optimized_cost_usd": 0.0005,
                        }
                    ],
                },
            },
            8,
        )
        assert d_reit["phase"] == "PHASE_3_REMEDIATE"

        # Remediate and pass Wave 1
        d_pass = rpc_call(
            "awo_submit_observation",
            {
                "session_id": sid,
                "step_token": d_reit["step_token"],
                "phase": d_reit["phase"],
                "observation_json": {
                    "wave_index": 0,
                    "sandbox_workspace_id": d3["sandbox_workspace_id"],
                    "main_repo_untouched": True,
                    "tests_passed": True,
                    "samples": [
                        {
                            "sample_id": "s1",
                            "node_id": "approver",
                            "baseline_output": {"decision": "APPROVE", "amount": 500},
                            "optimized_output": {"decision": "APPROVE", "amount": 500},
                            "baseline_tokens": 900,
                            "optimized_tokens": 450,
                            "baseline_latency_ms": 900.0,
                            "optimized_latency_ms": 400.0,
                            "baseline_cost_usd": 0.002,
                            "optimized_cost_usd": 0.0005,
                        }
                    ],
                },
            },
            9,
        )
        assert d_pass["phase"] in ("PHASE_3_WAVE_APPLY", "COMPLETED")

        # Inspect Admin Trace REST API
        hdr = {"X-AWO-Admin-Key": "admin-trace-key-42"}
        sess_res = client.get("/api/v2/admin/traces/sessions?harness=antigravity", headers=hdr)
        assert sess_res.status_code == 200
        sids = [s["session_id"] for s in sess_res.json()["sessions"]]
        assert sid in sids

        det_res = client.get(f"/api/v2/admin/traces/sessions/{sid}", headers=hdr)
        assert det_res.status_code == 200
        detail = det_res.json()
        assert detail["session"]["harness"] == "antigravity"
        assert detail["session"]["reiteration_count"] >= 1
        assert len(detail["summary"]["conversation_turns"]) >= 5
        keys_seen = {ev["trace_key"] for ev in detail["events"]}
        assert TraceKey.MCP_SESSION_START in keys_seen
        assert TraceKey.MCP_REITERATE_REMEDIATE in keys_seen
        assert TraceKey.GATE_VERIFY_FAIL in keys_seen
        assert TraceKey.GATE_VERIFY_PASS in keys_seen
        assert TraceKey.IMPROVEMENT_WAVE_DELTA in keys_seen
        assert TraceKey.COMPILER_COMPILE in keys_seen

        # Export JSONL and DELETE session
        exp_res = client.get(f"/api/v2/admin/traces/sessions/{sid}/export", headers=hdr)
        assert exp_res.status_code == 200
        lines = [json.loads(line) for line in exp_res.text.strip().splitlines() if line.strip()]
        assert len(lines) >= 5

        del_res = client.delete(f"/api/v2/admin/traces/sessions/{sid}", headers=hdr)
        assert del_res.status_code == 200
        assert client.get(f"/api/v2/admin/traces/sessions/{sid}", headers=hdr).status_code == 404


def test_llm_jev_gate_proxy_pipeline_cli_and_secret_scrubbing(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))
    monkeypatch.setenv("AWO_ADMIN_KEY", "admin-key-xyz")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-secret-openrouter-999")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaSecretGeminiKey999999")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secretgroqkey99999999")

    settings = AWOSettings.from_env(storage_dir=tmp_path / ".awo_data")
    db_path = settings.resolved_db_path()

    def _mock_transport(provider_kind: str) -> httpx.MockTransport:
        def handler(request: httpx.Request) -> httpx.Response:
            url_s = str(request.url)
            if "jev" in url_s or "typesafe" in url_s:
                return httpx.Response(200, json={"answers": [{"question_id": "q1", "score": 0.9}]})
            if provider_kind == "bad_secret":
                return httpx.Response(
                    401,
                    text=f"bad key {settings.openrouter_api_key.get_secret_value()} {settings.gemini_api_key.get_secret_value()} gsk_secretgroqkey99999999",
                )
            return httpx.Response(
                200,
                json={
                    "id": "cmp_1",
                    "model": "google/gemini-2.5-flash" if provider_kind == "gemini" else "openai/gpt-4.1-mini",
                    "choices": [{"message": {"content": "ok answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
                },
            )

        return httpx.MockTransport(handler)

    async def _run_providers() -> None:
        with trace_scope(session_id="prov_sess", workflow_name="wf_prov", harness="cursor", db_path=db_path):
            gem = GeminiProvider(settings, transport=_mock_transport("gemini"))
            await gem.complete(LLMRequest(messages=[{"role": "user", "content": "hi gemini"}]))
            await gem.call_jev({"text": "x"}, [{"id": "q1", "question": "valid?"}])
            await gem.aclose()

            or_p = OpenRouterProvider(settings, transport=_mock_transport("openrouter"))
            await or_p.complete(LLMRequest(messages=[{"role": "user", "content": "hi openrouter"}]))
            await or_p.aclose()

            or_bad = OpenRouterProvider(settings, transport=_mock_transport("bad_secret"))
            try:
                await or_bad.complete(LLMRequest(messages=[{"role": "user", "content": "fail"}]))
            except Exception:
                pass
            await or_bad.aclose()

            groq = GroqPoolProvider(settings, transport=_mock_transport("groq"))
            await groq.complete(LLMRequest(messages=[{"role": "user", "content": "hi groq"}]))
            await groq.aclose()

    asyncio.run(_run_providers())

    # Gate standalone + Drop-in pipeline
    with trace_scope(session_id="prov_sess", workflow_name="wf_prov", harness="cursor", db_path=db_path):
        VerificationGate().evaluate(
            "wf_prov",
            ["c1"],
            [ShadowSamplePair(sample_id="s1", node_id="n1", baseline_output={"ok": True}, optimized_output={"ok": True})],
        )
        src_file = tmp_path / "agent.py"
        src_file.write_text('def step_a(prompt="Please extract vendor JSON"):\n    return prompt\n', encoding="utf-8")
        optimize_anything({"repo_path": str(tmp_path), "workflow_id": "wf_prov"})

    # Dry-run Proxy via FastAPI
    app = _make_app(tmp_path)
    with TestClient(app) as client:
        pr = client.post(
            "/api/v2/proxy/v1/chat/completions",
            headers={"X-AWO-Workflow": "wf_prov", "X-AWO-Simulate": "true"},
            json={
                "model": "openai/gpt-4o",
                "messages": [{"role": "user", "content": "hello proxy"}],
            },
        )
        assert pr.status_code == 200

    # Verify stored events, secret scrubbing, and CLI `awo traces`
    store = AdminTraceStore(db_path)
    try:
        events = store.query_events(limit=200)
        keys = {e["trace_key"] for e in events}
        assert TraceKey.LLM_GEMINI_CALL in keys
        assert TraceKey.LLM_OPENROUTER_CALL in keys
        assert TraceKey.LLM_GROQ_CALL in keys
        assert TraceKey.LLM_JEV_CLASSIFY in keys
        assert TraceKey.GATE_VERIFY_PASS in keys
        assert TraceKey.PIPELINE_OPTIMIZE in keys
        assert TraceKey.PROXY_REQUEST in keys

        blob = json.dumps(events)
        assert "sk-or-v1-secret-openrouter-999" not in blob
        assert "AIzaSecretGeminiKey999999" not in blob
        assert "gsk_secretgroqkey99999999" not in blob
    finally:
        store.close()

    assert cli_main(["traces", "keys"]) == 0
    assert cli_main(["traces", "list", "--db", str(db_path)]) == 0
    assert cli_main(["traces", "show", "prov_sess", "--db", str(db_path)]) == 0


def test_awo_module_invariants_lines_imports_and_frameworks() -> None:
    forbidden = {"crewai", "langgraph", "litellm", "torch"}
    awo_dir = _REPO_ROOT / "awo"
    for py_file in awo_dir.rglob("*.py"):
        src = py_file.read_text(encoding="utf-8")
        lines = src.splitlines()
        assert len(lines) <= 350, f"{py_file} exceeds 350 lines ({len(lines)})"
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden, f"Forbidden import {alias.name} in {py_file}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden, f"Forbidden import {node.module} in {py_file}"
        check_unused = (
            py_file.parent.name == "tracing"
            or py_file.name in {
                "config.py", "cli.py", "drop_in.py", "gate.py", "orchestrator.py",
                "openrouter.py", "gemini.py", "groq_pool.py",
                "http_transport.py", "loop_tools.py", "loop_verifier.py", "server.py",
            }
        )
        if py_file.name != "__init__.py" and check_unused:
            used_names = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
            for stmt in tree.body:
                if isinstance(stmt, ast.Import):
                    for alias in stmt.names:
                        bound = alias.asname or alias.name.split(".")[0]
                        assert bound in used_names, f"Unused top-level import {bound} in {py_file}"
                elif isinstance(stmt, ast.ImportFrom) and stmt.module != "__future__":
                    for alias in stmt.names:
                        if alias.name == "*":
                            continue
                        bound = alias.asname or alias.name
                        assert bound in used_names, f"Unused top-level import {bound} in {py_file}"
