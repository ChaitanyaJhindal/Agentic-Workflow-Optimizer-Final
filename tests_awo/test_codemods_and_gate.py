"""
Phase 4 unit tests: Lossless LibCST/TS Codemods, Isolated Code Sandbox (SHA-256 original immutability),
Async Shadow Replay, 4-Tier Gate w/ Swap-Consistent Judge, Paired Bootstrap 95% CIs, and Pareto Frontier.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx

from awo.codemods import apply_codemods_to_repo, apply_python_codemods, apply_ts_codemods
from awo.config import AWOSettings
from awo.evaluation import (
    VerificationGate,
    evaluate_swap_consistent_pair,
    paired_bootstrap_ci,
    select_pareto_verified_configs,
)
from awo.providers import GroqPoolProvider
from awo.sandbox import IsolatedCodeSandbox, ShadowReplayRunner


def test_python_and_ts_lossless_codemods_preserve_comments():
    py_src = '''# Keep this top comment untouched
from openai import OpenAI

client = OpenAI()  # client comment

def extract_fields(doc):
    # Preserve inner comment
    resp = client.chat.completions.create(
        model="openai/gpt-oss-120b",
        messages=[
            {"role": "system", "content": "Please ensure that you carefully extract fields."},
            {"role": "user", "content": doc},
        ],
    )
    return resp
'''
    specs = [
        {"type": "inject_proxy_base_url", "proxy_url": "http://127.0.0.1:8100/v1"},
        {"type": "model_swap", "node_id": "extract_fields", "from_model": "openai/gpt-oss-120b", "to_model": "openai/gpt-oss-20b"},
        {"type": "prompt_rewrite", "node_id": "extract_fields", "original_prompt": "Please ensure that you carefully extract fields.", "optimized_prompt": "Extract fields."},
    ]
    res = apply_python_codemods(py_src, specs, file_path="wf.py")
    assert res.syntax_valid and res.modified
    assert "# Keep this top comment untouched" in res.modified_source
    assert "# Preserve inner comment" in res.modified_source
    assert "http://127.0.0.1:8100/v1" in res.modified_source
    assert "openai/gpt-oss-20b" in res.modified_source
    assert "Extract fields." in res.modified_source
    assert "--- a/wf.py" in res.unified_diff and "+++ b/wf.py" in res.unified_diff

    ts_src = """// TypeScript client
const openai = new OpenAI();
const r = await openai.chat.completions.create({ model: 'gpt-4o', system: 'Verbose system instructions' });
"""
    ts_res = apply_ts_codemods(
        ts_src,
        [
            {"type": "inject_proxy_base_url", "proxy_url": "http://127.0.0.1:8100/v1"},
            {"type": "model_swap", "from_model": "gpt-4o", "to_model": "gpt-4o-mini"},
        ],
        file_path="wf.ts",
    )
    assert ts_res.syntax_valid and ts_res.modified
    assert "baseURL" in ts_res.modified_source and "gpt-4o-mini" in ts_res.modified_source


def test_isolated_sandbox_preserves_original_hashes_and_runs_tests(tmp_path: Path):
    repo = tmp_path / "client_repo"
    repo.mkdir()
    (repo / "wf.py").write_text(
        '''
def get_model():
    return dict(model="openai/gpt-oss-120b")["model"]
''',
        encoding="utf-8",
    )
    (repo / "test_wf.py").write_text(
        '''
from wf import get_model
assert get_model() in ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
''',
        encoding="utf-8",
    )

    cms = apply_codemods_to_repo(
        repo,
        [{"type": "model_swap", "source_file": "wf.py", "from_model": "openai/gpt-oss-120b", "to_model": "openai/gpt-oss-20b"}],
    )
    assert len(cms) == 1 and cms[0].modified
    # Apply verify test script in temp sandbox while proving repo on disk wasn't modified
    sb = IsolatedCodeSandbox().run_in_sandbox(repo, cms, test_command=["python", "test_wf.py"])
    assert sb.original_unchanged is True
    assert sb.command_passed is True and sb.command_exit_code == 0
    assert "openai/gpt-oss-120b" in (repo / "wf.py").read_text(encoding="utf-8")


def test_shadow_replay_and_4tier_statistical_gate(monkeypatch):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    settings = AWOSettings(explicit_groq_keys=["gsk_mock_key_1234567890abcdef"])

    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "model": "openai/gpt-oss-20b",
                "choices": [{"message": {"content": json.dumps({"invoice_id": "INV-999", "decision": "APPROVE", "note": "Total valid match"})}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
            },
        )

    prov = GroqPoolProvider(settings=settings, transport=httpx.MockTransport(handler))
    runner = ShadowReplayRunner(prov)
    samples = [
        {
            "sample_id": f"s{i}",
            "node_id": "audit",
            "prompt": f"Audit {i}",
            "baseline_output": {"invoice_id": f"INV-{i}", "decision": "APPROVE", "note": "Total valid match"},
            "baseline_latency_ms": 500.0,
            "baseline_tokens": 200,
            "baseline_cost_usd": 0.0002,
        }
        for i in range(5)
    ]

    async def _run():
        try:
            return await runner.replay_samples("wf_gate", samples, model_override="openai/gpt-oss-20b")
        finally:
            await prov.aclose()

    shadow = asyncio.run(_run())
    assert shadow.total_replayed == 5

    # Swap-consistent judge verification (consistent vs positional-biased)
    consistent = evaluate_swap_consistent_pair(
        {"decision": "APPROVE"},
        {"decision": "APPROVE"},
        lambda a, b: {"equivalent": True, "winner": "tie", "score": 0.96},
    )
    assert consistent["swap_consistent"] is True and consistent["equivalent"] is True

    biased = evaluate_swap_consistent_pair(
        {"decision": "APPROVE"},
        {"decision": "APPROVE"},
        lambda a, b: {"equivalent": False, "winner": "A", "score": 0.8},  # always prefers A regardless of swap!
    )
    assert biased["swap_consistent"] is False and biased["equivalent"] is False

    # Full 4-Tier Gate + Paired Bootstrap 95% CI
    rep = VerificationGate().evaluate(
        "wf_gate",
        ["route_audit"],
        shadow.sample_pairs,
        judge_callable=lambda a, b: {"equivalent": True, "winner": "tie", "score": 0.95},
    )
    assert rep.passed is True
    assert rep.tier1_decision_flips == 0  # INV-999 vs INV-0 ignored!
    assert rep.cost_delta_pct > 50.0
    assert rep.cost_ci95[0] <= rep.cost_delta_pct <= rep.cost_ci95[1]

    # Paired bootstrap sanity + Pareto selection
    delta, ci = paired_bootstrap_ci([100.0, 120.0, 110.0], [50.0, 60.0, 55.0])
    assert delta == 50.0 and ci == [50.0, 50.0]

    r_cheap = rep.model_copy(update={"candidate_ids": ["cheap"], "cost_delta_pct": 90.0, "latency_delta_pct": 40.0})
    r_fast = rep.model_copy(update={"candidate_ids": ["fast"], "cost_delta_pct": 30.0, "latency_delta_pct": 80.0})
    r_dom = rep.model_copy(update={"candidate_ids": ["dom"], "cost_delta_pct": 20.0, "latency_delta_pct": 20.0})
    pareto = select_pareto_verified_configs([r_cheap, r_fast, r_dom])
    assert {tuple(r.candidate_ids) for r in pareto} == {("cheap",), ("fast",)}
    assert r_dom.pareto_optimal is False
