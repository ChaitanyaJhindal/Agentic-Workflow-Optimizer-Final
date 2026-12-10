"""
Phase 5 unit & integration tests:
  - Tamper-evident SHA-256 SavingsLedger + gain-share invoice + tamper detection
  - OpenAI-compatible Proxy Gateway (`/v1/chat/completions`, caching, routing, `/v1/awo/*`)
  - GitHub App PR Linter & Automated PR Patch Creator (+ mocked PR API submission)
  - AWO CLI subcommands & AWO MCP Server tools
  - `/api/v2/*` Enterprise Control Plane routes mounted on Workplace FastAPI app
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import sys
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from awo.billing import SavingsLedger
from awo.cli import main as cli_main
from awo.config import AWOSettings
from awo.gateway import create_proxy_app
from awo.integrations.github_app import PRCreator, PRLinter
from awo.mcp import (
    create_awo_mcp_server,
    tool_awo_analyze_traces,
    tool_awo_generate_codemod_diff,
    tool_awo_get_savings_report,
    tool_awo_propose_optimizations,
    tool_awo_scan_repo,
    tool_awo_verify_equivalence,
)
from awo.providers import GroqPoolProvider


def test_savings_ledger_sha256_chain_and_tamper_detection(tmp_path: Path):
    db = tmp_path / "ledger.sqlite3"
    ledger = SavingsLedger(db)
    try:
        ledger.record_saving(
            tenant_id="acme_corp",
            workflow_id="invoice_wf",
            mechanism="model_routing",
            model_requested="openai/gpt-oss-120b",
            model_routed="openai/gpt-oss-20b",
            tokens_saved=0,
            baseline_cost_usd=1.00,
            optimized_cost_usd=0.50,
        )
        ledger.record_saving(
            tenant_id="acme_corp",
            workflow_id="invoice_wf",
            mechanism="cache_exact",
            model_requested="openai/gpt-oss-120b",
            model_routed="openai/gpt-oss-120b",
            tokens_saved=5000,
            baseline_cost_usd=0.50,
            optimized_cost_usd=0.0,
        )
        assert ledger.verify_chain()["valid"] is True

        inv = ledger.generate_gain_share_invoice("acme_corp", gain_share_pct=20.0, platform_fee_usd=100.0)
        assert inv["verified_savings_usd"] == 1.0
        assert inv["gain_share_fee_usd"] == 0.2
        assert inv["total_invoice_due_usd"] == 100.2
        assert inv["net_customer_retained_usd"] == 0.8
        assert inv["chain_verified"] is True

        # Tamper directly with SQLite row and prove integrity check catches it immediately
        conn = sqlite3.connect(str(db))
        conn.execute("UPDATE savings_ledger SET saved_usd = 9999.0 WHERE id = 1")
        conn.commit()
        conn.close()

        tamper_res = ledger.verify_chain()
        assert tamper_res["valid"] is False
    finally:
        ledger.close()


def test_openai_compatible_proxy_routing_cache_and_billing(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    settings = AWOSettings(
        storage_dir=tmp_path / "awo_data",
        explicit_groq_keys=["gsk_mock_proxy_key_1234567890abcdef"],
    )
    upstream_calls = 0

    def handler(req: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        body = json.loads(req.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "id": f"cmpl_{upstream_calls}",
                "model": body["model"],
                "choices": [{"message": {"role": "assistant", "content": '{"vendor": "ACME"}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 1000, "completion_tokens": 500, "total_tokens": 1500},
            },
        )

    prov = GroqPoolProvider(settings=settings, transport=httpx.MockTransport(handler))
    app = create_proxy_app(settings=settings, provider=prov)
    client = TestClient(app)

    try:
        assert client.get("/health").json()["status"] == "ok"
        assert len(client.get("/v1/models").json()["data"]) >= 6

        req_payload = {
            "model": "openai/gpt-oss-120b",
            "messages": [
                {"role": "system", "content": "Extract JSON vendor cleanly."},
                {"role": "user", "content": "Invoice from ACME"},
            ],
            "temperature": 0.0,
        }
        headers = {"X-AWO-Tenant": "tenant_alpha", "X-AWO-Workflow": "inv_wf", "X-AWO-Policy": "balanced"}

        # First call: MISS -> complexity-routed to fast Groq model + recorded saving
        r1 = client.post("/v1/chat/completions", json=req_payload, headers=headers)
        assert r1.status_code == 200
        assert r1.headers["x-awo-cache"] == "MISS"
        assert r1.headers["x-awo-model-routed"] != "openai/gpt-oss-120b"
        assert upstream_calls == 1

        # Second call: exact cache HIT -> 0 upstream calls
        r2 = client.post("/v1/chat/completions", json=req_payload, headers=headers)
        assert r2.status_code == 200
        assert r2.headers["x-awo-cache"] == "HIT-exact"
        assert upstream_calls == 1

        stats = client.get("/v1/awo/stats").json()
        assert stats["cache"]["exact_hits"] == 1
        sav = client.get("/v1/awo/savings?tenant_id=tenant_alpha").json()
        assert sav["total_events"] == 2
        assert sav["total_saved_usd"] > 0
        assert sav["chain_integrity"]["valid"] is True

        inv = client.get("/v1/awo/invoice?tenant_id=tenant_alpha&gain_share_pct=20").json()
        assert inv["chain_verified"] is True and inv["gain_share_fee_usd"] > 0
    finally:
        asyncio.run(prov.aclose())
        app.state.cache.close()
        app.state.ledger.close()


def test_github_pr_linter_and_creator_sandbox(tmp_path: Path):
    repo = tmp_path / "sample_repo"
    repo.mkdir()
    (repo / "wf.py").write_text(
        '''
from openai import OpenAI
client = OpenAI()

def extract_fields(doc):
    return client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Please ensure that you carefully extract JSON fields from document."},
            {"role": "user", "content": doc},
        ],
    )
''',
        encoding="utf-8",
    )

    lint_rep = PRLinter().lint_repo(repo, provider="groq", monthly_run_volume=50_000)
    assert "AWO Cost & Latency Optimization Audit" in lint_rep.markdown_comment
    assert lint_rep.estimated_monthly_savings_usd > 0

    specs = [sp for c in lint_rep.plan.candidates for sp in c.codemod_specs]
    bundle = PRCreator().create_patch_bundle(
        repo,
        specs,
        estimated_monthly_savings_usd=lint_rep.estimated_monthly_savings_usd,
    )
    assert bundle.sandbox_verified is True
    assert bundle.original_unchanged is True
    assert "wf.py" in bundle.files_changed
    assert "--- a/wf.py" in bundle.unified_diff

    # Test mocked GitHub PR creation REST call
    def gh_handler(req: httpx.Request) -> httpx.Response:
        assert "/repos/org/ai-app/pulls" in str(req.url)
        return httpx.Response(201, json={"number": 42, "html_url": "https://github.com/org/ai-app/pull/42"})

    pr_resp = asyncio.run(
        PRCreator().open_github_pr(
            repo_full_name="org/ai-app",
            head_branch=bundle.branch_name,
            base_branch="main",
            bundle=bundle,
            github_token="ghp_testmocktoken1234567890",
            transport=httpx.MockTransport(gh_handler),
        )
    )
    assert pr_resp["number"] == 42


def test_cli_and_mcp_tools(tmp_path: Path, capsys):
    repo = tmp_path / "cli_repo"
    repo.mkdir()
    (repo / "app.py").write_text(
        '''
from groq import Groq
client = Groq()
def classify(x):
    return client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[{"role": "system", "content": "Please ensure that you classify category JSON."}, {"role": "user", "content": x}],
    )
''',
        encoding="utf-8",
    )

    assert cli_main(["scan", str(repo)]) == 0
    scan_out = json.loads(capsys.readouterr().out)
    assert scan_out["workflow_id"] == "cli_repo"

    assert cli_main(["optimize", str(repo), "--diff"]) == 0
    opt_out = json.loads(capsys.readouterr().out)
    assert "plan" in opt_out and len(opt_out["plan"]["candidates"]) >= 1

    db = tmp_path / "sav.sqlite3"
    assert cli_main(["savings", "--db", str(db)]) == 0
    sav_out = json.loads(capsys.readouterr().out)
    assert sav_out["summary"]["chain_integrity"]["valid"] is True

    # MCP server + all 6 direct tool helpers
    srv = create_awo_mcp_server()
    assert srv is not None
    assert tool_awo_scan_repo(str(repo))["workflow_id"] == "cli_repo"
    assert "stats" in tool_awo_analyze_traces(str(repo))
    plan_d = tool_awo_propose_optimizations(str(repo))
    specs = [sp for c in plan_d["candidates"] for sp in c["codemod_specs"]]
    assert "files" in tool_awo_generate_codemod_diff(str(repo), specs)
    eq_rep = tool_awo_verify_equivalence(
        "cli_repo",
        ["route_classify"],
        [{"sample_id": "s1", "node_id": "classify", "baseline_output": {"decision": "OK"}, "optimized_output": {"decision": "OK"}}],
    )
    assert eq_rep["passed"] is True
    assert "summary" in tool_awo_get_savings_report(db_path=str(db))


def test_target_mas_api_v2_enterprise_routes(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("GROQ_API_KEY_1", "gsk_api_v2_mock_1234567890abcdef")

    tmas_root = Path(__file__).resolve().parent.parent / "Target-MAS-Dataset-main"
    if str(tmas_root) not in sys.path:
        sys.path.insert(0, str(tmas_root))

    from api.main import create_app

    app = create_app(project_root=tmp_path)
    client = TestClient(app)

    h = client.get("/api/v2/health")
    assert h.status_code == 200 and h.json()["status"] == "ok"

    pool = client.get("/api/v2/pool")
    assert pool.status_code == 200
    assert "gsk_api_v2_mock_1234567890abcdef" not in pool.text
    assert pool.json()["groq_pool"]["total_slots"] >= 1

    # Path traversal blocked strictly
    bad = client.post("/api/v2/scan", json={"repo_path": "../../etc/passwd"})
    assert bad.status_code == 400

    # Snippet scan + optimize returns workflow graph, plan & unified diffs
    snippet = {
        "workflow_id": "v2_demo",
        "source_files": [
            {
                "file_path": "wf.py",
                "content": 'from openai import OpenAI\nclient = OpenAI()\ndef extract(x):\n    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Please ensure that you extract JSON."}, {"role":"user","content":x}])\n',
            }
        ],
    }
    sc = client.post("/api/v2/scan", json=snippet)
    assert sc.status_code == 200 and sc.json()["nodes"][0]["node_id"] == "extract"

    opt = client.post("/api/v2/optimize", json=snippet)
    assert opt.status_code == 200
    body = opt.json()
    assert len(body["plan"]["candidates"]) >= 1
    assert len(body["diffs"]) >= 1

    sav = client.get("/api/v2/savings")
    assert sav.status_code == 200 and sav.json()["summary"]["chain_integrity"]["valid"] is True
