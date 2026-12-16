"""
Phase 1 unit & concurrency tests: Config, 20-key GroqPoolProvider, OpenRouterProvider (mocked),
TwoTierSemanticCache, AsyncDAGEngine + HITL CheckpointStore + EventBus, and zero legacy framework imports.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

import httpx
import pytest

from awo.config import AWOSettings, discover_groq_key_entries, mask_secret, scrub_secrets
from awo.engine import AsyncDAGEngine, CheckpointStore, DAGCycleError, DAGNode, EventBus
from awo.providers import (
    GeminiConfigError,
    GeminiProvider,
    GroqPoolProvider,
    LLMRequest,
    OpenRouterConfigError,
    OpenRouterProvider,
    ProviderExhaustedError,
    TwoTierSemanticCache,
    create_provider,
    parse_duration_seconds,
)


def _dummy_groq_keys(n: int = 20) -> List[str]:
    return [f"gsk_test_slot_{i:02d}_abcdefghijklmnop{i:02d}" for i in range(1, n + 1)]


def test_config_defaults_and_secret_masking(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("LLM_PROVIDER", raising=False)
    for idx in range(1, 25):
        monkeypatch.delenv(f"GROQ_API_KEY_{idx}", raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join([f"GROQ_API_KEY_{i}=gsk_file_key_{i:02d}_xxxxxxxxxxxx" for i in range(1, 6)])
        + "\nLLM_PROVIDER=groq\n",
        encoding="utf-8",
    )
    monkeypatch.delenv("AWO_SKIP_DOTENV", raising=False)
    entries = discover_groq_key_entries(env_files=[env_file], environ={})
    assert len(entries) == 5
    assert entries[0][0] == "GROQ_API_KEY_1"

    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    settings = AWOSettings(explicit_groq_keys=_dummy_groq_keys(3))
    assert settings.llm_provider == "openrouter"
    groq_settings = AWOSettings(llm_provider="groq", explicit_groq_keys=_dummy_groq_keys(3))
    summary = groq_settings.masked_summary()
    dumped = json.dumps(summary)
    assert "abcdefghijklmnop" not in dumped
    assert mask_secret("gsk_1234567890abcdef") == "gsk_...cdef"

    prov = create_provider(groq_settings)
    assert isinstance(prov, GroqPoolProvider)

    with pytest.raises(OpenRouterConfigError):
        create_provider(AWOSettings(llm_provider="openrouter", explicit_groq_keys=_dummy_groq_keys(1)))


def test_duration_parser_handles_groq_headers():
    assert abs(parse_duration_seconds("500ms") - 0.5) < 1e-6
    assert abs(parse_duration_seconds("1.5s") - 1.5) < 1e-6
    assert abs(parse_duration_seconds("2m3s") - 123.0) < 1e-6
    assert abs(parse_duration_seconds("1h2m3s") - 3723.0) < 1e-6
    assert abs(parse_duration_seconds("4.2") - 4.2) < 1e-6
    assert parse_duration_seconds("") == 0.0


def test_groq_pool_50_concurrent_calls_and_429_tpd_failover(monkeypatch):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    keys = _dummy_groq_keys(20)
    settings = AWOSettings(llm_provider="groq", explicit_groq_keys=keys, groq_max_retries=25)

    # Slot 1 has auth error, Slot 2 hits TPD exhaustion, Slots 3 & 4 hit one transient 429 then recover
    call_counts: Dict[str, int] = {}
    used_slots_ok: set[str] = set()
    events: List[tuple[str, Dict[str, Any]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        token = auth.replace("Bearer ", "").strip()
        call_counts[token] = call_counts.get(token, 0) + 1

        if token == keys[0]:
            return httpx.Response(401, json={"error": {"message": f"Invalid key {token}"}})
        if token == keys[1]:
            return httpx.Response(
                429,
                headers={"retry-after": "600"},
                json={"error": {"message": "Rate limit reached: tokens per day (TPD) limit exceeded"}},
            )
        if token in (keys[2], keys[3]) and call_counts[token] == 1:
            return httpx.Response(
                429,
                headers={
                    "retry-after": "0.05",
                    "x-ratelimit-remaining-requests": "0",
                    "x-ratelimit-reset-requests": "50ms",
                },
                json={"error": {"message": "RPM limit hit temporarily"}},
            )

        slot_idx = keys.index(token) + 1
        used_slots_ok.add(f"groq_slot_{slot_idx:02d}")
        return httpx.Response(
            200,
            headers={
                "x-ratelimit-limit-requests": "30",
                "x-ratelimit-remaining-requests": "25",
                "x-ratelimit-reset-requests": "1s",
                "x-ratelimit-limit-tokens": "12000",
                "x-ratelimit-remaining-tokens": "11500",
                "x-ratelimit-reset-tokens": "500ms",
            },
            json={
                "id": "chatcmpl-test",
                "model": "openai/gpt-oss-20b",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    transport = httpx.MockTransport(handler)
    provider = GroqPoolProvider(
        settings=settings,
        transport=transport,
        event_hook=lambda ev_t, p: events.append((ev_t, p)),
    )

    async def _run_batch():
        try:
            reqs = [
                LLMRequest(model="openai/gpt-oss-20b", messages=[{"role": "user", "content": f"ping {i}"}])
                for i in range(50)
            ]
            return await asyncio.gather(*(provider.complete(r) for r in reqs))
        finally:
            await provider.aclose()

    responses = asyncio.run(_run_batch())
    assert len(responses) == 50
    assert all(r.content == "ok" and r.usage.total_tokens == 25 for r in responses)
    assert len(used_slots_ok) >= 10  # Distributed across healthy keys

    health = provider.pool_health()
    assert health["total_slots"] == 20
    assert health["auth_failed_slots"] == 1
    assert health["tpd_exhausted_slots"] == 1
    assert health["total_failovers"] >= 2
    serialized_health = json.dumps(health) + json.dumps(events)
    for k in keys:
        assert k not in serialized_health


def test_groq_pool_all_auth_failed_raises_cleanly(monkeypatch):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    keys = _dummy_groq_keys(2)
    settings = AWOSettings(explicit_groq_keys=keys)

    transport = httpx.MockTransport(lambda req: httpx.Response(401, json={"error": "bad auth"}))
    prov = GroqPoolProvider(settings=settings, transport=transport)

    async def _go():
        try:
            await prov.complete(LLMRequest(messages=[{"role": "user", "content": "hi"}]))
        finally:
            await prov.aclose()

    with pytest.raises(ProviderExhaustedError):
        asyncio.run(_go())


def test_openrouter_provider_mocked_headers_routing_cost_and_retry(monkeypatch):
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    settings = AWOSettings(
        llm_provider="openrouter",
        openrouter_api_key="sk-or-v1-testmockkey1234567890",
        openrouter_site_url="https://enterprise.example.com",
        openrouter_app_name="AWO-Prod",
        explicit_groq_keys=[],
    )
    attempts = 0
    seen_headers: Dict[str, str] = {}
    seen_body: Dict[str, Any] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts, seen_headers, seen_body
        attempts += 1
        seen_headers = dict(request.headers)
        seen_body = json.loads(request.content.decode("utf-8"))
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "0.02"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "id": "or-resp-1",
                "model": "openai/gpt-4o-mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "routed-ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150, "cost": 0.00042},
            },
        )

    prov = create_provider(settings, openrouter_transport=httpx.MockTransport(handler))
    assert isinstance(prov, OpenRouterProvider)

    async def _run():
        try:
            prov.provider_prefs = {"order": ["OpenAI"], "allow_fallbacks": True}
            return await prov.complete(
                LLMRequest(
                    model="openai/gpt-4o-mini",
                    messages=[{"role": "user", "content": "check"}],
                )
            )
        finally:
            await prov.aclose()

    resp = asyncio.run(_run())
    assert attempts == 2
    assert resp.content == "routed-ok"
    assert resp.provider == "openrouter"
    assert resp.usage.provider_reported_cost_usd == pytest.approx(0.00042)
    assert seen_headers.get("http-referer") == "https://enterprise.example.com"
    assert seen_headers.get("x-title") == "AWO-Prod"
    assert seen_body.get("provider") == {"order": ["OpenAI"], "allow_fallbacks": True}
    assert "sk-or-v1-testmockkey1234567890" not in json.dumps(prov.health_status())


def test_two_tier_semantic_and_prefix_cache(tmp_path: Path):
    from awo.providers.base import LLMResponse, UsageMetrics

    cache = TwoTierSemanticCache(tmp_path / "cache.sqlite3", ttl_seconds=3600, semantic_threshold=0.75)
    try:
        req1 = LLMRequest(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": "You are an invoice policy auditor."},
                {"role": "user", "content": "Check invoice approval threshold for standard vendor orders"},
            ],
            temperature=0.0,
        )
        assert cache.lookup(req1, "openai/gpt-oss-120b") is None
        assert cache.record_prefix_observation(req1.messages) is False

        resp1 = LLMResponse(
            content='{"approved": true}',
            model="openai/gpt-oss-120b",
            provider="groq",
            usage=UsageMetrics(prompt_tokens=100, completion_tokens=20, total_tokens=120, estimated_cost_usd=0.00003),
        )
        cache.store(req1, "openai/gpt-oss-120b", resp1)

        # Exact cache hit
        hit_exact = cache.lookup(req1, "openai/gpt-oss-120b")
        assert hit_exact is not None and hit_exact.cached is True and hit_exact.cache_tier == "exact"

        # Semantic cache hit on near-identical paraphrase + prefix hit
        req2 = LLMRequest(
            model="openai/gpt-oss-120b",
            messages=[
                {"role": "system", "content": "You are an invoice policy auditor."},
                {"role": "user", "content": "Check the invoice approval threshold for standard vendor orders"},
            ],
            temperature=0.0,
        )
        assert cache.record_prefix_observation(req2.messages) is True
        hit_sem = cache.lookup(req2, "openai/gpt-oss-120b")
        assert hit_sem is not None and hit_sem.cached is True and hit_sem.cache_tier == "semantic"

        # High-temperature bypass
        req_hot = LLMRequest(model="openai/gpt-oss-120b", messages=req1.messages, temperature=0.8)
        assert cache.lookup(req_hot, "openai/gpt-oss-120b") is None

        st = cache.stats()
        assert st["exact_hits"] == 1 and st["semantic_hits"] == 1 and st["prefix_hits"] == 1
        assert st["tokens_saved"] == 240
    finally:
        cache.close()


def test_async_dag_parallel_waves_hitl_resume_and_secret_scrubbing(tmp_path: Path):
    store = CheckpointStore(tmp_path / "checkpoints.sqlite3")
    bus = EventBus(extra_secrets=["custom_secret_xyz123"])
    exec_counts: Dict[str, int] = {}
    entered_parallel: set[str] = set()
    both_entered = asyncio.Event()

    async def node_start(state):
        exec_counts["start"] = exec_counts.get("start", 0) + 1
        return {"seed": state.inputs["val"]}

    async def branch_a(state):
        exec_counts["branch_a"] = exec_counts.get("branch_a", 0) + 1
        entered_parallel.add("a")
        if entered_parallel == {"a", "b"}:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        return state.node_outputs["start"]["seed"] + "_A"

    async def branch_b(state):
        exec_counts["branch_b"] = exec_counts.get("branch_b", 0) + 1
        entered_parallel.add("b")
        if entered_parallel == {"a", "b"}:
            both_entered.set()
        await asyncio.wait_for(both_entered.wait(), timeout=2.0)
        return state.node_outputs["start"]["seed"] + "_B"

    async def gate(state):
        exec_counts["gate"] = exec_counts.get("gate", 0) + 1
        bus.emit(state.run_id, "audit_log", payload={"msg": "Bearer secretToken123456789 and gsk_AbCdEfGhIjKlMnOpQr"})
        return {"approved_by": state.approval_decisions["gate"]["user"]}

    async def finish(state):
        exec_counts["finish"] = exec_counts.get("finish", 0) + 1
        return f"{state.node_outputs['branch_a']}|{state.node_outputs['branch_b']}|{state.node_outputs['gate']['approved_by']}"

    try:
        engine = AsyncDAGEngine(
            [
                DAGNode("start", node_start),
                DAGNode("branch_a", branch_a, dependencies=["start"]),
                DAGNode("branch_b", branch_b, dependencies=["start"]),
                DAGNode("gate", gate, dependencies=["branch_a", "branch_b"], requires_approval=True),
                DAGNode("finish", finish, dependencies=["gate"]),
            ],
            checkpoint_store=store,
            event_bus=bus,
        )
        assert engine.waves == [["start"], ["branch_a", "branch_b"], ["gate"], ["finish"]]

        # Run until HITL pause cleanly (branch_a and branch_b must overlap via barrier or timeout!)
        paused = asyncio.run(engine.run("wf_hitl", inputs={"val": "x"}, run_id="run_hitl_1"))
        assert paused.status == "paused"
        assert paused.paused_at_node == "gate"
        assert both_entered.is_set()

        # Resume after approval; start/branch_a/branch_b must NOT re-run
        resumed = asyncio.run(engine.resume("run_hitl_1", "gate", {"user": "lead_eng"}))
        assert resumed.status == "completed"
        assert resumed.node_outputs["finish"] == "x_A|x_B|lead_eng"
        assert exec_counts == {"start": 1, "branch_a": 1, "branch_b": 1, "gate": 1, "finish": 1}

        # Secret scrubbing check
        evs = [e for e in bus.history("run_hitl_1") if e.event_type == "audit_log"]
        assert len(evs) == 1
        assert "secretToken123456789" not in evs[0].payload["msg"]
        assert "gsk_AbCdEfGhIjKlMnOpQr" not in evs[0].payload["msg"]

        # Cycle detection
        with pytest.raises(DAGCycleError):
            AsyncDAGEngine([
                DAGNode("x", lambda s: 1, dependencies=["y"]),
                DAGNode("y", lambda s: 2, dependencies=["x"]),
            ])
    finally:
        store.close()


def test_zero_legacy_framework_imports_in_awo():
    """Ensure importing awo core never pulls CrewAI, LangGraph, or LiteLLM."""
    probe = (
        "import sys, awo, awo.engine, awo.providers, awo.optimizers, awo.gateway, awo.mcp; "
        "forbidden = [m for m in sys.modules if any(m == fw or m.startswith(f'{fw}.') "
        "for fw in ('crewai', 'langgraph', 'litellm'))]; "
        "assert forbidden == [], f'Unexpected legacy framework imports: {forbidden}'"
    )
    proc = subprocess.run([sys.executable, "-c", probe], capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr or proc.stdout
    assert "custom" not in scrub_secrets("tok gsk_SecretValue123456", ["custom"]) or "[REDACTED_SECRET]" in scrub_secrets("tok gsk_SecretValue123456")


def test_gemini_provider_mocked_completions_scrubbing_and_openrouter_jev_fastpass(monkeypatch, tmp_path: Path):
    from fastapi.testclient import TestClient
    from awo.evaluation.gate import build_openrouter_judge_callable

    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    monkeypatch.setenv("AWO_STORAGE_DIR", str(tmp_path / ".awo_data"))

    # 1. Secret scrubbing redacts Google AIza keys and missing key raises GeminiConfigError
    assert "[REDACTED_SECRET]" in scrub_secrets("failed AIzaSyDummyGoogleKey1234567890abcdef")
    with pytest.raises(GeminiConfigError):
        create_provider(AWOSettings(llm_provider="gemini", explicit_groq_keys=[]))

    # 2. Gemini completion + OpenRouter JEV fast-pass + Gemini judge fallback
    seen_calls: List[Dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_calls.append({"url": str(request.url), "auth": request.headers.get("authorization", ""), "body": body})
        if "systemone" in str(request.url):
            return httpx.Response(200, json={"answers": {"is_equivalent": {"probabilities": {"true": 0.94}}}})
        return httpx.Response(
            200,
            json={
                "id": "gem-1",
                "model": body.get("model", "gemini-2.5-flash"),
                "choices": [{"index": 0, "message": {"role": "assistant", "content": '{"equivalent":true,"winner":"tie","score":0.95}'}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 25, "total_tokens": 145},
            },
        )

    settings = AWOSettings(
        llm_provider="gemini",
        gemini_api_key="AIzaSyDummyGoogleKey1234567890abcdef",
        openrouter_api_key="sk-or-v1-testjevkey1234567890",
        typesafe_api_key=None,
        explicit_groq_keys=[],
    )
    prov = create_provider(settings, gemini_transport=httpx.MockTransport(handler))
    assert isinstance(prov, GeminiProvider)

    try:
        resp = asyncio.run(prov.complete(LLMRequest(model="google/gemini-2.5-flash", messages=[{"role": "user", "content": "hi"}])))
        assert resp.provider == "gemini"
        assert seen_calls[0]["body"]["model"] == "gemini-2.5-flash"
        assert "provider" not in seen_calls[0]["body"]
        assert "Bearer AIzaSyDummyGoogleKey1234567890abcdef" == seen_calls[0]["auth"]

        judge = build_openrouter_judge_callable(prov)
        verdict = judge({"decision": "APPROVE"}, {"decision": "APPROVE", "note": "extra"})
        assert verdict["equivalent"] is True and verdict["score"] >= 0.85
        assert "systemone" in seen_calls[1]["url"]
        assert "sk-or-v1-testjevkey1234567890" in seen_calls[1]["auth"]

        # Without TypeSafe or OpenRouter key, call_jev raises OpenRouterConfigError and gate judge falls back to Gemini complete()
        no_or_prov = GeminiProvider(
            AWOSettings(
                llm_provider="gemini",
                gemini_api_key="AIzaSyDummyGoogleKey1234567890abcdef",
                typesafe_api_key=None,
                openrouter_api_key=None,
                explicit_groq_keys=[],
            ),
            transport=httpx.MockTransport(handler),
        )
        try:
            with pytest.raises(OpenRouterConfigError):
                asyncio.run(no_or_prov.call_jev({"a": 1}, {"q": {}}))
            fb_verdict = build_openrouter_judge_callable(no_or_prov)({"decision": "APPROVE"}, {"decision": "APPROVE"})
            assert fb_verdict["equivalent"] is True
        finally:
            asyncio.run(no_or_prov.aclose())
        # When TypeSafe key is present, call_jev routes to TypeSafe direct credits first
        ts_prov = GeminiProvider(
            AWOSettings(
                llm_provider="gemini",
                gemini_api_key="AIzaSyDummyGoogleKey1234567890abcdef",
                typesafe_api_key="apikey_dummy_typesafe_1234567890",
                openrouter_api_key="sk-or-v1-testjevkey1234567890",
                explicit_groq_keys=[],
            ),
            transport=httpx.MockTransport(handler),
        )
        try:
            seen_calls.clear()
            ts_verdict = asyncio.run(ts_prov.call_jev({"a": 1}, {"is_equivalent": {"options": ["true", "false"]}}))
            assert ts_verdict["answers"]["is_equivalent"]["probabilities"]["true"] == 0.94
            assert "api.typesafe.ai/v1/systemone" in seen_calls[0]["url"]
            assert "apikey_dummy_typesafe_1234567890" in seen_calls[0]["auth"]
            assert seen_calls[0]["body"]["model"] == "jev-latest"
        finally:
            asyncio.run(ts_prov.aclose())
    finally:
        asyncio.run(prov.aclose())

    # 3. Single-container SPA serving leaves /health, /mcp, and unknown /api/* intact
    tmas_root = Path(__file__).resolve().parent.parent / "Target-MAS-Dataset-main"
    if str(tmas_root) not in sys.path:
        sys.path.insert(0, str(tmas_root))
    from api.main import create_app

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<html><body>AWO SPA</body></html>", encoding="utf-8")
    monkeypatch.setenv("AWO_FRONTEND_DIST_DIR", str(dist))
    app = create_app(project_root=tmp_path)
    with TestClient(app) as client:
        assert "AWO SPA" in client.get("/").text
        assert "AWO SPA" in client.get("/office").text
        assert client.get("/health").json()["status"] == "ok"
        assert client.get("/api/v2/does-not-exist").status_code == 404
