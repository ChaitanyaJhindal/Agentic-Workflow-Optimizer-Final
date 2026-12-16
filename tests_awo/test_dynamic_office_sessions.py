"""End-to-end tests for Dynamic Codebase Sessions & 2D Pixel Office sync (Drop, MCP, Proxy, PR)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from fastapi.testclient import TestClient

_TMAS_ROOT = Path(__file__).resolve().parent.parent / "Target-MAS-Dataset-main"
if str(_TMAS_ROOT) not in sys.path:
    sys.path.insert(0, str(_TMAS_ROOT))

from api.main import create_app


_SAMPLE_AGENT = '''
from openai import OpenAI

client = OpenAI()

def classify_ticket(ticket: str):
    """Please ensure that you carefully classify ticket urgency and category."""
    return client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Please ensure that you carefully extract valid JSON category and urgency."},
            {"role": "user", "content": ticket},
        ],
    )
'''


def test_dynamic_sessions_empty_by_default_and_drop_upload_populates_office(tmp_path: Path) -> None:
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        # Zero hardcoded Target-MAS workflows exposed in /api/v2/sessions!
        empty = client.get("/api/v2/sessions")
        assert empty.status_code == 200
        assert empty.json() == []
        assert client.get("/api/v2/sessions/latest").json()["session"] is None

        # Option 1: Multipart upload infers codebase name cleanly without any hardcoding
        resp = client.post(
            "/api/v2/drop/upload",
            files=[("files", ("support_bot/triage_classifier.py", _SAMPLE_AGENT.encode("utf-8"), "text/x-python"))],
            data={"provider": "openrouter", "monthly_run_volume": "50000"},
        )
        assert resp.status_code == 200
        drop_data = resp.json()
        assert drop_data["workflow_id"] == "support_bot"
        sid = drop_data["session_id"]

        sessions = client.get("/api/v2/sessions").json()
        assert len(sessions) == 1
        assert sessions[0]["workflow_id"] == sid
        assert sessions[0]["workflow_name"] == "support_bot"
        assert sessions[0]["source"] == "drop_ui"
        assert sessions[0]["agent_count"] >= 1

        bundle = client.get(f"/api/v2/sessions/{sid}").json()
        assert bundle["overview"]["workflow_name"] == "support_bot"
        assert len(bundle["overview"]["agents"]) >= 1
        assert bundle["overview"]["agents"][0]["source_file"]
        assert bundle["overview"]["agents"][0]["historical_mean_latency_seconds"] is None
        assert bundle["baseline"]["replay_traces"] == []
        assert bundle["summary"]["telemetry_mode"] == "static_estimate"
        assert bundle["report_bundle"]["json_report_path"] is None
        assert bundle["report_bundle"]["markdown_report_path"] is None
        assert len(bundle["review"]["candidates"]) >= 1
        assert bundle["results"]["evaluation_mode"] == "equivalence"
        assert "AWO Cost & Latency Optimization Audit (`support_bot`)" in bundle["report_bundle"]["markdown_report"]

        # Human Gate Approval persists on dynamic session
        first_cid = bundle["review"]["candidates"][0]["candidate_id"]
        app_resp = client.post(
            f"/api/v2/sessions/{sid}/approve",
            json={"selected_candidate_ids": [first_cid], "risk_acknowledged_candidate_ids": []},
        )
        assert app_resp.status_code == 200
        assert [c["candidate_id"] for c in app_resp.json()["overview"]["approved_candidates"]] == [first_cid]

        # Delete session removes it cleanly
        del_resp = client.delete(f"/api/v2/sessions/{sid}")
        assert del_resp.status_code == 200 and del_resp.json()["deleted"] is True
        assert client.get("/api/v2/sessions").json() == []


def test_remote_mcp_and_verify_sync_to_office_and_websocket(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("AWO_ENABLE_LEGACY_MCP_TOOLS", "1")
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        with client.websocket_connect("/ws/enterprise") as ws:
            mcp_call = client.post(
                "/mcp",
                json={
                    "jsonrpc": "2.0",
                    "id": 1,
                    "method": "tools/call",
                    "params": {
                        "name": "awo_optimize_anything",
                        "arguments": {
                            "provider": "openrouter",
                            "source_files_json": {"billing/invoice_parser.py": _SAMPLE_AGENT},
                        },
                    },
                },
            )
            assert mcp_call.status_code == 200
            mcp_payload = json.loads(mcp_call.json()["result"]["content"][0]["text"])
            assert mcp_payload["session_id"]

            # WebSocket should stream session_updated for live UI auto-refresh
            seen_sync = False
            for _ in range(10):
                ev = ws.receive_json()
                if ev.get("stage") == "session_updated" and ev.get("source") == "mcp_agent":
                    seen_sync = True
                    break
            assert seen_sync

        # Attach 4-tier equivalence verification via Option 2 MCP verify tool
        ver_call = client.post(
            "/mcp",
            json={
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "awo_verify_equivalence",
                    "arguments": {
                        "workflow_id": "inline_bundle",
                        "candidate_ids_json": ["route_1"],
                        "samples_json": [
                            {
                                "sample_id": "s1",
                                "node_id": "classify_ticket",
                                "baseline_output": {"decision": "APPROVE", "category": "billing"},
                                "optimized_output": {"decision": "APPROVE", "category": "billing"},
                                "baseline_latency_ms": 800,
                                "optimized_latency_ms": 300,
                                "baseline_cost_usd": 0.002,
                                "optimized_cost_usd": 0.0003,
                            }
                        ],
                    },
                },
            },
        )
        assert ver_call.status_code == 200

        latest = client.get("/api/v2/sessions/latest").json()["session"]
        assert latest is not None
        assert latest["source"] == "mcp_agent"
        assert latest["verification"]["passed"] is True
        assert latest["results"]["combined_result"]["quality_status"] == "VERIFIED PASSED"


def test_proxy_and_pr_lint_spawn_dynamic_sessions_and_enforce_api_key(tmp_path: Path, monkeypatch) -> None:
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        # Option 3 Live Proxy calls (MISS then exact HIT)
        for _ in range(2):
            p_resp = client.post(
                "/api/v2/proxy/v1/chat/completions",
                headers={
                    "X-AWO-Tenant": "acme",
                    "X-AWO-Workflow": "billing_flow",
                    "X-AWO-Agent": "invoice_extractor",
                    "X-AWO-Simulate": "true",
                },
                json={
                    "model": "openai/gpt-oss-120b",
                    "messages": [{"role": "user", "content": "Extract JSON vendor and total."}],
                },
            )
            assert p_resp.status_code == 200

        # Option 3 PR Linter
        pr_resp = client.post(
            "/api/v2/pr-lint",
            json={
                "workflow_id": "checkout_pr",
                "source_files": [{"file_path": "checkout_agent.py", "content": _SAMPLE_AGENT}],
                "provider": "openrouter",
            },
        )
        assert pr_resp.status_code == 200
        assert pr_resp.json()["session_id"].startswith("pr_")

        sessions = client.get("/api/v2/sessions").json()
        sources = {s["source"] for s in sessions}
        assert "proxy_api" in sources
        assert "github_pr" in sources

        proxy_sess = next(s for s in sessions if s["source"] == "proxy_api")
        proxy_bundle = client.get(f"/api/v2/sessions/{proxy_sess['session_id']}").json()
        assert proxy_bundle["overview"]["agents"][0]["agent_id"] == "invoice_extractor"
        dims = set(proxy_bundle["overview"]["discovered_candidates_by_dimension"].keys())
        assert "model_selection" in dims and "caching" in dims

        # Enable hosted API key -> /api/v2/sessions requires auth, while /health stays open for cron job!
        monkeypatch.setenv("AWO_API_KEY", "secret-host-key-123")
        assert client.get("/health").status_code == 200
        assert client.get("/api/v2/sessions").status_code == 401
        assert client.get("/api/v2/sessions", headers={"X-AWO-API-Key": "secret-host-key-123"}).status_code == 200
