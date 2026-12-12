"""
Tests for AWO v2.1 3-Option Visual Platform, Cross-Process ActivityLog,
Universal Format Ingestion (.zip/.ipynb/.go/.toml/arbitrary trace .json),
and FastAPI Enterprise v2 Upload/Skill/Verify/PR-Lint/Proxy/WebSocket endpoints.
"""

from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from awo.drop_in import _extract_zip_safely, optimize_anything
from awo.engine.activity_log import ActivityLog


def test_activity_log_wal_scrubbing_and_tailing(tmp_path: Path):
    db = tmp_path / "act.sqlite3"
    log = ActivityLog(db)
    try:
        e1 = log.emit(
            "sess_1",
            "mcp_agent",
            "graph",
            "completed",
            "Scanned repo with secret gsk_secret1234567890abcdef",
            detail="Bearer sk-or-v1-abc123456789012345",
            metrics={"nodes": 3},
        )
        e2 = log.emit("sess_1", "proxy_api", "proxy_cache", "completed", "Cache HIT", detail="saved")
        assert "gsk_" not in e1["title"]
        assert "sk-or-v1-" not in e1["detail"]
        assert "[REDACTED_SECRET]" in e1["title"]

        tail = log.recent(since_id=e1["id"])
        assert len(tail) == 1 and tail[0]["event_id"] == e2["event_id"]
    finally:
        log.close()


def test_universal_formats_zip_ipynb_go_toml_and_arbitrary_json_trace(tmp_path: Path):
    # 1. Zip-slip protection check
    bad_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("../escape.py", "print('bad')")
    with pytest.raises(ValueError, match="Unsafe zip member"):
        _extract_zip_safely(bad_zip, tmp_path / "unpack_bad")

    # 2. Safe polyglot ZIP (.ipynb + .go + .toml + arbitrarily named trace export JSON)
    good_zip = tmp_path / "polyglot_bundle.zip"
    nb_doc = {
        "cells": [
            {
                "cell_type": "code",
                "source": [
                    "%pip install openai\n",
                    "from openai import OpenAI\n",
                    "client = OpenAI()\n",
                    "def nb_extract(x):\n",
                    '    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Please ensure that you extract JSON vendor."},{"role":"user","content":x}])\n',
                ],
            }
        ],
        "nbformat": 4,
    }
    go_src = 'package main\nvar url = "https://openrouter.ai/api/v1/chat/completions"\nvar model = "openai/gpt-4o"\nvar sysPrompt = "You are a strict billing classifier. Return JSON category cleanly."\n'
    toml_src = '[agents.triage]\nrole = "Triage Bot"\nmodel = "openai/gpt-oss-120b"\nsystem_prompt = "You are a concise triage classifier returning strictly JSON status tags."\n'
    my_export = json.dumps([
        {"trace_id": "tr_1", "step": "nb_extract", "model": "openai/gpt-oss-120b", "input_tokens": 500, "output_tokens": 90, "latency_ms": 620, "status": "ok"},
        {"trace_id": "tr_2", "step": "nb_extract", "model": "openai/gpt-oss-120b", "input_tokens": 510, "output_tokens": 85, "latency_ms": 610, "status": "ok"},
    ])
    with zipfile.ZipFile(good_zip, "w") as zf:
        zf.writestr("notebooks/extract.ipynb", json.dumps(nb_doc))
        zf.writestr("cmd/service.go", go_src)
        zf.writestr("config/prompts.toml", toml_src)
        zf.writestr("exports/my_export.json", my_export)

    res = optimize_anything(good_zip, workflow_id="poly_zip_wf", activity_db_path=tmp_path / "awo.sqlite3")
    nids = {n["node_id"] for n in res["graph"]["nodes"]}
    assert "nb_extract" in nids
    assert "service_llm" in nids
    assert "agents_triage" in nids
    assert res["index_counts"]["traces"] == 2
    assert len(res["pipeline_steps"]) == 6
    assert len(res["plan"]["candidates"]) >= 1


def test_enterprise_v2_upload_skill_verify_prlint_proxy_and_ws(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-key-abcdef1234567890")
    monkeypatch.setenv("GROQ_API_KEY_1", "gsk_api_v2_mock_1234567890abcdef")

    tmas_root = Path(__file__).resolve().parent.parent / "Target-MAS-Dataset-main"
    if str(tmas_root) not in sys.path:
        sys.path.insert(0, str(tmas_root))

    from api.main import create_app

    client = TestClient(create_app(project_root=tmp_path))

    # 1. Option 1: Multipart ZIP upload -> Drop-Anything pipeline + unified diffs
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "worker.py",
            'from openai import OpenAI\nclient = OpenAI()\ndef classify_ticket(t):\n    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Please ensure that you carefully extract ticket category JSON."},{"role":"user","content":t}])\n',
        )
    buf.seek(0)
    up = client.post(
        "/api/v2/drop/upload",
        files=[("files", ("bundle.zip", buf.getvalue(), "application/zip"))],
        data={"workflow_id": "ui_upload_wf", "provider": "openrouter", "monthly_run_volume": "50000"},
    )
    assert up.status_code == 200
    up_body = up.json()
    assert up_body["workflow_id"] == "ui_upload_wf"
    assert len(up_body["pipeline_steps"]) == 6
    assert len(up_body["diffs"]) >= 1
    assert len(up_body["uploaded_files"]) == 1

    # Inline Trace Analyst query
    q_res = client.post(
        "/api/v2/query",
        json={
            "workflow_id": "q_inline",
            "recipe": "cost_pareto",
            "source_files": [
                {"file_path": "events.csv", "content": "run_id,step,llm_model,input_tokens,tokens_out,elapsed_seconds,status\nr1,triage,openai/gpt-oss-120b,600,80,0.9,ok\n"}
            ],
        },
    )
    assert q_res.status_code == 200 and len(q_res.json()["rows"]) == 1

    # 2. Option 2: Skill + MCP config bundle & 4-Tier Gate pass/reject
    sk = client.get("/api/v2/skill")
    assert sk.status_code == 200
    sk_body = sk.json()
    tools_blob = json.dumps(sk_body["mcp_tools"])
    assert "awo_begin_optimization" in tools_blob and "awo_submit_observation" in tools_blob
    assert "remote_mcp_configs" in sk_body and sk_body["remote_mcp_url"].endswith("/mcp")
    for ide in ("antigravity", "cursor", "claude_code", "windsurf"):
        assert ide in sk_body["mcp_configs"]
        assert ide in sk_body["remote_mcp_configs"]

    v_ok = client.post(
        "/api/v2/verify",
        json={
            "workflow_id": "ui_upload_wf",
            "candidate_ids": ["route_1"],
            "samples": [{"baseline_output": '{"decision":"APPROVE"}', "optimized_output": '{"decision":"APPROVE"}'}],
        },
    )
    assert v_ok.status_code == 200 and v_ok.json()["passed"] is True

    v_flip = client.post(
        "/api/v2/verify",
        json={
            "workflow_id": "ui_upload_wf",
            "candidate_ids": ["route_1"],
            "samples": [{"baseline_output": '{"decision":"APPROVE"}', "optimized_output": '{"decision":"REJECT"}'}],
        },
    )
    assert v_flip.status_code == 200 and v_flip.json()["passed"] is False and v_flip.json()["tier1_decision_flips"] == 1

    # 3. Option 3: PR Linter + 2x Proxy Dry-Run proving Route -> Exact Cache HIT -> SHA-256 Ledger
    pr = client.post(
        "/api/v2/pr-lint",
        json={
            "source_files": [
                {"file_path": "agent.py", "content": 'from openai import OpenAI\nclient = OpenAI()\ndef extract(x):\n    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Please ensure that you extract JSON."},{"role":"user","content":x}])\n'}
            ]
        },
    )
    assert pr.status_code == 200 and len(pr.json()["findings"]) >= 1

    proxy_headers = {"X-AWO-Tenant": "acme_ui", "X-AWO-Policy": "balanced", "X-AWO-Simulate": "true"}
    proxy_body = {"model": "openai/gpt-4o", "messages": [{"role": "user", "content": "Extract JSON vendor and total"}]}
    p1 = client.post("/api/v2/proxy/v1/chat/completions", json=proxy_body, headers=proxy_headers)
    assert p1.status_code == 200 and p1.headers["X-AWO-Cache"] == "MISS"
    p2 = client.post("/api/v2/proxy/v1/chat/completions", json=proxy_body, headers=proxy_headers)
    assert p2.status_code == 200 and p2.headers["X-AWO-Cache"].startswith("HIT-")

    sav = client.get("/api/v2/savings?tenant_id=acme_ui")
    assert sav.status_code == 200 and sav.json()["summary"]["total_saved_usd"] > 0 and sav.json()["summary"]["chain_integrity"]["valid"] is True

    # Activity stream + WebSocket initial replay
    act = client.get("/api/v2/activity?limit=30")
    assert act.status_code == 200
    sources = {ev["source"] for ev in act.json()["events"]}
    assert {"drop_ui", "mcp_agent", "github_pr", "proxy_api"} <= sources

    with client.websocket_connect("/ws/enterprise") as ws:
        ev = ws.receive_json()
        assert "event_id" in ev


def test_remote_http_mcp_and_render_api_key_auth(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("AWO_ENABLE_LEGACY_MCP_TOOLS", "1")
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))
    monkeypatch.setenv("AWO_API_KEY", "render_secret_token_987")
    monkeypatch.setenv("LLM_PROVIDER", "openrouter")
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-v1-test-key-abcdef1234567890")
    monkeypatch.setenv("GROQ_API_KEY_1", "gsk_api_v2_mock_1234567890abcdef")

    tmas_root = Path(__file__).resolve().parent.parent / "Target-MAS-Dataset-main"
    if str(tmas_root) not in sys.path:
        sys.path.insert(0, str(tmas_root))

    from starlette.websockets import WebSocketDisconnect
    from api.main import create_app

    client = TestClient(create_app(project_root=tmp_path))

    # 1. Health endpoints stay public for 15-min Render keep-alive cron jobs
    assert client.get("/health").status_code == 200
    assert client.get("/api/v2/health").status_code == 200

    # 2. Protected endpoints reject missing credentials with 401
    assert client.get("/api/v2/pool").status_code == 401
    assert client.post("/mcp", json={"jsonrpc": "2.0", "id": 1, "method": "initialize"}).status_code == 401

    bearer = {"Authorization": "Bearer render_secret_token_987"}
    xhdr = {"X-AWO-API-Key": "render_secret_token_987"}
    assert client.get("/api/v2/pool", headers=xhdr).status_code == 200

    # 3. Skill bundle includes remote HTTPS MCP configs with auth header template
    sk = client.get("/api/v2/skill", headers=bearer)
    assert sk.status_code == 200
    sk_data = sk.json()
    assert sk_data["auth_required"] is True
    assert "headers" in sk_data["remote_mcp_configs"]["cursor"]["mcpServers"]["awo-optimizer-remote"]

    # 4. Full Remote Streamable HTTP MCP JSON-RPC 2.0 session (zero local path)
    init_res = client.post("/mcp", headers=bearer, json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_res.status_code == 200 and "protocolVersion" in init_res.json()["result"]

    notif_res = client.post("/mcp", headers=bearer, json={"jsonrpc": "2.0", "method": "notifications/initialized"})
    assert notif_res.status_code == 202

    tools_res = client.post("/mcp", headers=bearer, json={"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_res.status_code == 200
    tool_map = {t["name"]: t for t in tools_res.json()["result"]["tools"]}
    assert "source_files_json" in tool_map["awo_optimize_anything"]["inputSchema"]["properties"]

    remote_src = {
        "remote_agent.py": 'from openai import OpenAI\nclient = OpenAI()\ndef triage(doc):\n    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Please ensure that you classify priority JSON."},{"role":"user","content":doc}])\n'
    }
    call_res = client.post(
        "/mcp",
        headers=bearer,
        json={
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "awo_optimize_anything",
                "arguments": {"source_files_json": json.dumps(remote_src), "provider": "openrouter"},
            },
        },
    )
    assert call_res.status_code == 200
    rpc_out = call_res.json()["result"]
    assert rpc_out["isError"] is False
    parsed_payload = json.loads(rpc_out["content"][0]["text"])
    assert len(parsed_payload["diffs"]) >= 1
    assert len(parsed_payload["plan"]["candidates"]) >= 1

    # 5. WebSocket /ws/enterprise enforces ?api_key= when AWO_API_KEY is set
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/enterprise?api_key=wrong_key") as ws_bad:
            ws_bad.receive_json()

    with client.websocket_connect("/ws/enterprise?api_key=render_secret_token_987") as ws_ok:
        ev = ws_ok.receive_json()
        assert "event_id" in ev

