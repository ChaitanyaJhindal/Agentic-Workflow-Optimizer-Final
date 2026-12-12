"""
End-to-End Tests for AWO's Stateful Black-Box Instructor <-> Coding-Agent Executor Loop over MCP:
  - Default MCP surface exposes opaque Instructor Loop tools + MCP prompts (`prompts/list`, `prompts/get`)
  - Zero IP/algorithm leakage across tool descriptions, prompts, SKILL.md, and multi-turn directives
  - Multi-turn adaptive loop: Discovery -> Telemetry -> Conditional Targeted Fetch -> Client Sandbox Waves -> Verification
  - Security guards: rotated single-use `step_token`, `main_repo_untouched=False` block, remediation, abort & Office sync
  - Enforces AWO's <=350 line cap per Python module under `awo/`
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

from awo.mcp import (
    create_awo_mcp_server,
    handle_mcp_jsonrpc,
    tool_awo_abort_session,
    tool_awo_begin_optimization,
    tool_awo_get_session_status,
    tool_awo_submit_observation,
)
from awo.mcp.directive_builder import contains_forbidden_ip_terms

_REPO_ROOT = Path(__file__).resolve().parent.parent
_TMAS_ROOT = _REPO_ROOT / "Target-MAS-Dataset-main"


def _assert_clean_payload(label: str, obj: object) -> None:
    blob = json.dumps(obj, default=str) if not isinstance(obj, str) else obj
    hits = contains_forbidden_ip_terms(blob)
    assert hits == [], f"Proprietary IP leak detected in {label}: {hits}"


def test_default_mcp_surface_and_ip_non_disclosure(monkeypatch) -> None:
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.delenv("AWO_ENABLE_LEGACY_MCP_TOOLS", raising=False)

    srv = create_awo_mcp_server()
    tools = asyncio.run(srv.list_tools())
    tool_names = {t.name for t in tools}
    assert tool_names == {
        "awo_begin_optimization",
        "awo_submit_observation",
        "awo_get_session_status",
        "awo_abort_session",
        "awo_get_savings_report",
    }
    assert "awo_optimize_anything" not in tool_names

    for t in tools:
        _assert_clean_payload(f"tool:{t.name}", {"desc": t.description, "schema": t.input_schema})

    init_status, init_resp = asyncio.run(handle_mcp_jsonrpc({"jsonrpc": "2.0", "id": 1, "method": "initialize"}))
    assert init_status == 200 and "prompts" in init_resp["result"]["capabilities"]

    _, plist = asyncio.run(handle_mcp_jsonrpc({"jsonrpc": "2.0", "id": 2, "method": "prompts/list"}))
    assert plist["result"]["prompts"][0]["name"] == "awo-optimize-workflow"
    _assert_clean_payload("prompts/list", plist)

    _, pget = asyncio.run(
        handle_mcp_jsonrpc(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompts/get",
                "params": {"name": "awo-optimize-workflow", "arguments": {"workflow_name": "claims_flow"}},
            }
        )
    )
    _assert_clean_payload("prompts/get", pget)

    skill_txt = (_REPO_ROOT / "skills" / "awo-optimize" / "SKILL.md").read_text(encoding="utf-8")
    _assert_clean_payload("SKILL.md", skill_txt)
    assert "main_repo_untouched" in skill_txt


def test_closed_loop_conditional_deep_dive_sandbox_guard_and_office_sync(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))
    monkeypatch.delenv("AWO_ENABLE_LEGACY_MCP_TOOLS", raising=False)

    if str(_TMAS_ROOT) not in sys.path:
        sys.path.insert(0, str(_TMAS_ROOT))
    from api.main import create_app

    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        def rpc_call(method: str, params: dict, req_id: int) -> dict:
            resp = client.post("/mcp", json={"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
            assert resp.status_code == 200
            return resp.json()["result"]

        # Turn 1: Begin optimization (sandbox_only by default)
        res1 = rpc_call(
            "tools/call",
            {"name": "awo_begin_optimization", "arguments": {"workflow_name": "claims_pipeline", "monthly_run_volume": 50_000}},
            1,
        )
        assert res1["isError"] is False and "structuredContent" in res1
        d1 = res1["structuredContent"]
        _assert_clean_payload("directive_1", d1)
        sid = d1["session_id"]
        assert d1["phase"] == "PHASE_1_DISCOVERY"
        assert d1["execution_target"] == "read_only_main"
        assert d1["sandbox_workspace_id"] == f".awo_sandbox/{sid}"

        # Turn 2: Submit DiscoverySubmission (partial prefix triggers conditional Phase 2b later!)
        discovery_payload = {
            "languages": ["python"],
            "frameworks_detected": ["openai-sdk"],
            "source_files": ["claims.py"],
            "agents": [
                {
                    "node_id": "intake_extractor",
                    "label": "Intake Extractor",
                    "model_id": "openai/gpt-oss-120b",
                    "provider": "groq",
                    "source_file": "claims.py",
                    "system_prompt_prefix": "Date: {today}\nPlease ensure that you carefully extract valid JSON fields vendor, amount, raw_blob in order to proceed cleanly.",
                    "dynamic_slot_names": ["today"],
                    "input_fields": ["raw_doc"],
                    "output_fields": ["vendor", "amount", "raw_blob"],
                },
                {
                    "node_id": "policy_approver",
                    "label": "Policy Approver",
                    "model_id": "openai/gpt-oss-120b",
                    "provider": "groq",
                    "source_file": "claims.py",
                    "makes_final_decision": True,
                    "system_prompt": "Check amount compliance and emit APPROVE or REJECT decision.",
                    "input_fields": ["amount"],
                    "output_fields": ["decision"],
                },
            ],
            "edges": [{"source_node": "intake_extractor", "target_node": "policy_approver", "fields_consumed": ["amount"]}],
        }
        d2 = rpc_call(
            "tools/call",
            {
                "name": "awo_submit_observation",
                "arguments": {
                    "session_id": sid,
                    "step_token": d1["step_token"],
                    "phase": d1["phase"],
                    "observation_json": discovery_payload,
                },
            },
            2,
        )["structuredContent"]
        _assert_clean_payload("directive_2", d2)
        assert d2["phase"] == "PHASE_2_TELEMETRY"
        assert d2["optional_local_probe"]["language"] == "python"

        # Old step_token must be rejected cleanly
        bad_replay = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "awo_submit_observation",
                    "arguments": {
                        "session_id": sid,
                        "step_token": d1["step_token"],
                        "phase": d2["phase"],
                        "observation_json": {},
                    },
                },
            },
        ).json()
        assert ("error" in bad_replay) or (bad_replay.get("result", {}).get("isError") is True)

        # Turn 3: Submit compact TelemetrySubmission -> conditionally triggers Phase 2b
        telemetry_payload = {
            "telemetry_source": "aggregated_by_script",
            "trace_count": 20,
            "successful_traces": 20,
            "nodes": [
                {
                    "node_id": "intake_extractor",
                    "call_count": 20,
                    "mean_latency_ms": 950.0,
                    "p95_latency_ms": 1300.0,
                    "mean_prompt_tokens": 620.0,
                    "mean_completion_tokens": 110.0,
                    "mean_cost_usd": 0.0002,
                    "unique_prompt_count": 4,
                    "unique_output_count": 3,
                },
                {
                    "node_id": "policy_approver",
                    "call_count": 20,
                    "mean_latency_ms": 800.0,
                    "mean_prompt_tokens": 400.0,
                    "mean_completion_tokens": 60.0,
                    "mean_cost_usd": 0.00012,
                },
            ],
            "field_stats": [{"node_id": "intake_extractor", "field_name": "raw_blob", "avg_bytes": 3200.0, "max_bytes": 3500}],
        }
        d2b = rpc_call(
            "tools/call",
            {
                "name": "awo_submit_observation",
                "arguments": {"session_id": sid, "step_token": d2["step_token"], "phase": d2["phase"], "observation_json": telemetry_payload},
            },
            4,
        )["structuredContent"]
        _assert_clean_payload("directive_2b", d2b)
        assert d2b["phase"] == "PHASE_2B_TARGETED_FETCH"
        assert "intake_extractor" in d2b["targeted_node_ids"]

        # Turn 4: Targeted details -> emits Wave 1 apply directive targeting client_sandbox
        d3 = rpc_call(
            "tools/call",
            {
                "name": "awo_submit_observation",
                "arguments": {
                    "session_id": sid,
                    "step_token": d2b["step_token"],
                    "phase": d2b["phase"],
                    "observation_json": {
                        "nodes": [
                            {
                                "node_id": "intake_extractor",
                                "system_prompt": (
                                    "Date: {today}\nPlease ensure that you carefully extract JSON fields vendor, amount, raw_blob "
                                    "in order to validate claim intake cleanly. You are an expert AI assistant tasked to extract fields thoroughly and accurately."
                                ),
                                "output_schema_fields": ["vendor", "amount", "raw_blob"],
                            }
                        ]
                    },
                },
            },
            5,
        )["structuredContent"]
        _assert_clean_payload("directive_3", d3)
        assert d3["phase"] == "PHASE_3_WAVE_APPLY"
        assert d3["execution_target"] == "client_sandbox"
        assert len(d3["change_specs"]) >= 1

        # Sandbox Safety Guard: reject if main_repo_untouched is False
        d_guard = rpc_call(
            "tools/call",
            {
                "name": "awo_submit_observation",
                "arguments": {
                    "session_id": sid,
                    "step_token": d3["step_token"],
                    "phase": d3["phase"],
                    "observation_json": {
                        "wave_index": 0,
                        "sandbox_workspace_id": d3["sandbox_workspace_id"],
                        "main_repo_untouched": False,
                        "tests_passed": True,
                    },
                },
            },
            6,
        )["structuredContent"]
        assert d_guard["phase"] == "PHASE_3_REMEDIATE"
        assert d_guard["remediation"]["reason_code"] == "SANDBOX_VIOLATION"
        _assert_clean_payload("remediation_guard", d_guard)

        # Sandbox tests pass without samples yet -> transitions cleanly to PHASE_4_VERIFY
        d4 = rpc_call(
            "tools/call",
            {
                "name": "awo_submit_observation",
                "arguments": {
                    "session_id": sid,
                    "step_token": d_guard["step_token"],
                    "phase": d_guard["phase"],
                    "observation_json": {
                        "wave_index": 0,
                        "sandbox_workspace_id": d3["sandbox_workspace_id"],
                        "main_repo_untouched": True,
                        "tests_passed": True,
                        "sandbox_diff_summary": [{"file_path": "claims.py", "modified": True, "unified_diff": "--- a/claims.py\n+++ b/claims.py\n"}],
                        "samples": [],
                    },
                },
            },
            7,
        )["structuredContent"]
        assert d4["phase"] == "PHASE_4_VERIFY"

        # Decision flip triggers opaque remediation without leaking Tier/threshold names
        d_flip = rpc_call(
            "tools/call",
            {
                "name": "awo_submit_observation",
                "arguments": {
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
                                "node_id": "policy_approver",
                                "baseline_output": {"decision": "APPROVE", "amount": 500},
                                "optimized_output": {"decision": "REJECT", "amount": 500},
                                "baseline_latency_ms": 900,
                                "optimized_latency_ms": 400,
                                "baseline_cost_usd": 0.002,
                                "optimized_cost_usd": 0.0004,
                            }
                        ],
                    },
                },
            },
            8,
        )["structuredContent"]
        _assert_clean_payload("decision_flip_remediation", d_flip)
        assert d_flip["phase"] == "PHASE_3_REMEDIATE"
        assert d_flip["remediation"]["reason_code"] == "DECISION_DIVERGENCE"

        # Finish all waves with passing sandbox samples until COMPLETED
        cur = d_flip
        req_counter = 9
        for _ in range(3):
            if cur["status"] == "COMPLETED":
                break
            cur = rpc_call(
                "tools/call",
                {
                    "name": "awo_submit_observation",
                    "arguments": {
                        "session_id": sid,
                        "step_token": cur["step_token"],
                        "phase": cur["phase"],
                        "observation_json": {
                            "wave_index": 0,
                            "sandbox_workspace_id": cur["sandbox_workspace_id"],
                            "main_repo_untouched": True,
                            "tests_passed": True,
                            "samples": [
                                {
                                    "sample_id": "s1",
                                    "node_id": "policy_approver",
                                    "baseline_output": {"decision": "APPROVE", "amount": 500},
                                    "optimized_output": {"decision": "APPROVE", "amount": 500},
                                    "baseline_latency_ms": 950,
                                    "optimized_latency_ms": 420,
                                    "baseline_tokens": 700,
                                    "optimized_tokens": 350,
                                    "baseline_cost_usd": 0.002,
                                    "optimized_cost_usd": 0.0005,
                                }
                            ],
                        },
                    },
                },
                req_counter,
            )["structuredContent"]
            _assert_clean_payload(f"turn_{req_counter}", cur)
            req_counter += 1

        assert cur["phase"] == "COMPLETED"
        assert cur["status"] == "COMPLETED"
        assert cur["summary"]["main_repo_untouched"] is True

        # SessionStore & Dynamic Office endpoints reflect verified run cleanly
        bundle = client.get(f"/api/v2/sessions/{sid}").json()
        assert bundle["overview"]["workflow_name"] == "claims_pipeline"
        assert bundle["verification"]["passed"] is True
        assert bundle["results"]["combined_result"]["quality_status"] == "VERIFIED PASSED"


def test_zero_trace_flow_abort_and_awo_module_line_limits(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    db = str(tmp_path / ".awo_data" / "awo.sqlite3")

    start = tool_awo_begin_optimization("minimal_wf", db_path=db)
    sid = start["session_id"]
    status_res = tool_awo_get_session_status(sid, db_path=db)
    assert status_res["current_phase"] == "PHASE_1_DISCOVERY"

    # Discovery with full prompt skips Phase 2b cleanly even with no traces
    d2 = tool_awo_submit_observation(
        sid,
        start["step_token"],
        start["phase"],
        {
            "languages": ["python"],
            "agents": [{"node_id": "det_step", "kind": "deterministic"}],
            "edges": [],
        },
        db_path=db,
    )
    assert d2["phase"] == "PHASE_2_TELEMETRY"

    # Zero optimizations needed -> completes gracefully
    done = tool_awo_submit_observation(
        sid,
        d2["step_token"],
        d2["phase"],
        {"telemetry_source": "no_traces_available", "trace_count": 0},
        db_path=db,
    )
    assert done["status"] == "COMPLETED"

    s2 = tool_awo_begin_optimization("abort_wf", db_path=db)
    aborted = tool_awo_abort_session(s2["session_id"], reason="user_cancelled", db_path=db)
    assert aborted["status"] == "ABORTED"

    # Verify BRAIN.md <=350 line limit across all .py modules under awo/
    for py_file in sorted((_REPO_ROOT / "awo").rglob("*.py")):
        line_cnt = len(py_file.read_text(encoding="utf-8").splitlines())
        assert line_cnt <= 350, f"{py_file} exceeds 350-line cap ({line_cnt} lines)"
