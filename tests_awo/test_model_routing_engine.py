"""Comprehensive Stage 3 Verification Suite for Engine 2 (Arch 5 Universal Model Routing & Cascade)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any, Dict, List

from fastapi.testclient import TestClient

from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.config import AWOSettings
from awo.gateway.proxy import create_proxy_app
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ir.models import (
    AgentNode,
    ExecutionTrace,
    ModelConfig,
    PromptTemplate,
    SpanRecord,
    ToolSpec,
    WorkflowGraph,
)
from awo.mcp.directive_builder import contains_forbidden_ip_terms, translate_candidate_to_directive
from awo.optimizers.model_routing import analyze_model_routing
from awo.optimizers.orchestrator import OptimizationOrchestrator
from awo.optimizers.routing_models import RoutingPolicyConfig
from awo.providers.base import BaseLLMProvider, LLMRequest, LLMResponse, UsageMetrics
from awo.providers.openrouter_catalog import OpenRouterCatalogClient, merge_endpoints_telemetry, parse_openrouter_models_payload


def _synthetic_openrouter_payload(exp_soon: str) -> Dict[str, Any]:
    """100% synthetic OpenRouter `/api/v1/models` payload with invented vendor slugs (zero hardcoding)."""
    return {
        "data": [
            {
                "id": "openrouter/auto",
                "canonical_slug": "openrouter/auto",
                "context_length": 128000,
                "pricing": {"prompt": "-1", "completion": "-1"},
                "supported_parameters": ["tools", "response_format"],
            },
            {
                "id": "acme/nova-expiring-2026",
                "canonical_slug": "acme/nova-expiring-2026",
                "context_length": 128000,
                "expiration_date": exp_soon,
                "pricing": {"prompt": "0.00000001", "completion": "0.00000002"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["tools", "structured_outputs", "response_format"],
            },
            {
                "id": "acme/nova-nano-2026",
                "canonical_slug": "acme/nova-nano-2026-01",
                "context_length": 64000,
                "top_provider": {"context_length": 64000, "max_completion_tokens": 8192},
                "pricing": {"prompt": "0.00000010", "completion": "0.00000040", "input_cache_read": "0.00000002"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["tools", "structured_outputs", "response_format"],
                "zdr": True,
            },
            {
                "id": "zenith/balanced-4b-2026",
                "canonical_slug": "zenith/balanced-4b-2026-02",
                "context_length": 128000,
                "top_provider": {"context_length": 128000, "max_completion_tokens": 16384},
                "pricing": {"prompt": "0.00000030", "completion": "0.00000090"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["tools", "structured_outputs", "response_format"],
                "zdr": True,
            },
            {
                "id": "zenith/mid-14b-2026",
                "canonical_slug": "zenith/mid-14b-2026-03",
                "context_length": 128000,
                "top_provider": {"context_length": 128000, "max_completion_tokens": 16384},
                "pricing": {"prompt": "0.00000080", "completion": "0.00000200"},
                "architecture": {"input_modalities": ["text"], "output_modalities": ["text"]},
                "supported_parameters": ["tools", "structured_outputs", "response_format", "reasoning"],
                "zdr": False,
            },
            {
                "id": "acme/nova-pro-2026",
                "canonical_slug": "acme/nova-pro-2026-01",
                "context_length": 200000,
                "top_provider": {"context_length": 200000, "max_completion_tokens": 32768},
                "pricing": {"prompt": "0.00000500", "completion": "0.00001500"},
                "architecture": {"input_modalities": ["text", "image"], "output_modalities": ["text"]},
                "supported_parameters": ["tools", "structured_outputs", "response_format", "reasoning"],
                "zdr": True,
            },
        ]
    }


def _build_traces(wf_id: str, node_id: str, count: int = 20, *, base_model: str = "acme/nova-pro-2026-01") -> List[ExecutionTrace]:
    trs: List[ExecutionTrace] = []
    for i in range(count):
        approved = i % 4 != 3
        trs.append(
            ExecutionTrace(
                trace_id=f"tr_{i:02d}",
                workflow_id=wf_id,
                spans=[
                    SpanRecord(
                        span_id=f"sp_{i:02d}",
                        node_id=node_id,
                        model_id=base_model,
                        latency_ms=800.0 + (i % 3) * 100.0,
                        prompt_tokens=600 + i * 20,
                        completion_tokens=90 + i * 5,
                        cost_usd=0.0045,
                        input_payload={"invoice_id": f"INV-{1000 + i}", "amount": 500 + i * 50},
                        output_payload={"approved": approved, "tier": "standard" if approved else "review"},
                    )
                ],
            )
        )
    return trs


def _workflow(model_id: str = "acme/nova-pro-2026-01", with_tools: bool = True) -> WorkflowGraph:
    return WorkflowGraph(
        workflow_id="synth_wf",
        name="synth_wf",
        nodes=[
            AgentNode(
                node_id="extract_step",
                label="extract_step",
                model=ModelConfig(provider="openrouter", model_id=model_id),
                prompt=PromptTemplate(system_prompt="Extract invoice JSON strictly.", output_schema_fields=["approved", "tier"], estimated_prompt_tokens=600),
                tools=[ToolSpec(name="lookup_vendor", is_pure=True)] if with_tools else [],
                output_fields=["approved", "tier"],
                source_file="wf.py",
            )
        ],
    )


def test_idempotence_jitter_immunity_and_null_endpoints(tmp_path: Path) -> None:
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    exp_soon = (now + timedelta(days=5)).isoformat()
    snap = parse_openrouter_models_payload(_synthetic_openrouter_payload(exp_soon))

    # Attach endpoint telemetry with noisy latency & null telemetry cases
    ep_a = {"data": [{"status": "up", "uptime_last_30m": 0.99, "latency_last_30m": {"p50": 0.26, "p90": 0.42}, "throughput_last_30m": {"p50": 82.1}}]}
    ep_null = {"data": [{"status": "unknown", "uptime_last_30m": None, "latency_last_30m": None, "throughput_last_30m": None}]}
    ep_down = {"data": [{"status": "down", "uptime_last_30m": 0.40, "latency_last_30m": {"p50": 0.10, "p90": 0.20}, "throughput_last_30m": {"p50": 150.0}}]}

    updated_1 = [
        merge_endpoints_telemetry(m, ep_a if "nano" in m.model_id else (ep_down if "balanced" in m.model_id else ep_null))
        for m in snap.models
    ]
    from awo.providers.openrouter_catalog import compute_catalog_hash
    snap1 = snap.model_copy(update={"models": updated_1, "catalog_hash": compute_catalog_hash(updated_1)})

    # Jitter p50 0.26s -> 0.28s and TPS 82.1 -> 84.8 (both quantize to 300ms / 80 TPS -> identical catalog_hash!)
    ep_jitter = {"data": [{"status": "up", "uptime_last_30m": 0.99, "latency_last_30m": {"p50": 0.28, "p90": 0.44}, "throughput_last_30m": {"p50": 84.8}}]}
    updated_2 = [
        merge_endpoints_telemetry(m, ep_jitter if "nano" in m.model_id else (ep_down if "balanced" in m.model_id else ep_null))
        for m in snap.models
    ]
    snap2 = snap.model_copy(update={"models": updated_2, "catalog_hash": compute_catalog_hash(updated_2)})
    assert snap1.catalog_hash == snap2.catalog_hash

    wf = _workflow()
    traces = _build_traces("synth_wf", "extract_step", count=20)
    stats = correlate_static_and_runtime(wf, traces)

    def _runner(_nid, entry, samples, _prof):
        return [{"output": sp.output_payload, "latency_ms": 220.0} for sp in samples]

    slugs = []
    for run_i in range(5):
        s_use = snap1 if run_i < 3 else snap2
        cands, audit = analyze_model_routing(
            wf, stats, traces,
            provider="openrouter", catalog_snapshot=s_use, db_path=tmp_path / "routing.sqlite3",
            shadow_runner=_runner, now_utc=now, return_audit=True,
        )
        assert len(cands) == 1
        assert audit.decisions[0].selected_canonical_slug == "acme/nova-nano-2026-01"
        assert all(e.spec.model_id not in ("openrouter/auto", "acme/nova-expiring-2026", "zenith/balanced-4b-2026") for e in audit.decisions[0].shortlist)
        slugs.append((audit.decisions[0].selected_canonical_slug, audit.catalog_hash, audit.policy_hash))
    assert len(set(slugs)) == 1


def test_0flip_gate_closed_form_cascade_and_budget_cap(tmp_path: Path) -> None:
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    snap = parse_openrouter_models_payload(_synthetic_openrouter_payload((now + timedelta(days=5)).isoformat()))
    wf = _workflow()
    traces = _build_traces("synth_wf", "extract_step", count=20)
    stats = correlate_static_and_runtime(wf, traces)

    # Nano flips 1 of 15 samples (1/15 = 6.67% <= 35%); balanced passes all 15 samples cleanly!
    def _runner(_nid, entry, samples, _prof):
        outs = []
        for idx, sp in enumerate(samples):
            out = dict(sp.output_payload)
            if "nano" in entry.spec.model_id and idx == 0:
                out["approved"] = not out["approved"]
            outs.append({"output": out, "latency_ms": 200.0 if "nano" in entry.spec.model_id else 320.0})
        return outs

    cands, audit = analyze_model_routing(
        wf, stats, traces,
        provider="openrouter", catalog_snapshot=snap, db_path=tmp_path / "casc.sqlite3",
        shadow_runner=_runner, now_utc=now, return_audit=True,
    )
    assert len(cands) == 1
    dec = audit.decisions[0]
    nano_trial = next(t for t in dec.trials if "nano" in t.canonical_slug)
    assert nano_trial.tier1_decision_flips == 1
    # Cascade policy promotes nano + 1/15 escalation to pro cleanly with exact measured rate
    assert dec.strategy == "cascade_route"
    assert dec.cascade_policy is not None
    assert dec.cascade_policy.measured_escalation_rate == round(1.0 / 15.0, 4)

    # Disable cascade -> 0-flip gate rejects nano directly and picks balanced-4b cleanly
    pol_no_casc = RoutingPolicyConfig(enable_cascade=False)
    cands_nc, audit_nc = analyze_model_routing(
        wf, stats, traces,
        provider="openrouter", catalog_snapshot=snap, routing_policy=pol_no_casc,
        db_path=tmp_path / "no_casc.sqlite3", shadow_runner=_runner, now_utc=now, return_audit=True,
    )
    assert audit_nc.decisions[0].selected_canonical_slug == "zenith/balanced-4b-2026-02"
    assert audit_nc.decisions[0].strategy == "direct_route"

    # Tight budget cap $0.01 stops gracefully without overspending
    pol_cap = RoutingPolicyConfig(budget_per_node_usd=0.01)
    _, audit_cap = analyze_model_routing(
        wf, stats, traces,
        provider="openrouter", catalog_snapshot=snap, routing_policy=pol_cap,
        db_path=tmp_path / "cap.sqlite3", shadow_runner=_runner, now_utc=now, return_audit=True,
    )
    assert audit_cap.total_tournament_spend_usd <= 0.02


def test_hysteresis_hold_switch_and_eviction(tmp_path: Path) -> None:
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    wf = _workflow(with_tools=False)
    traces = _build_traces("synth_wf", "extract_step", count=20)
    stats = correlate_static_and_runtime(wf, traces)
    db = tmp_path / "hyst.sqlite3"

    base_payload = _synthetic_openrouter_payload((now + timedelta(days=5)).isoformat())
    # Keep balanced-4b ($0.30/$0.90) & pro ($5/$15) initially so balanced-4b gets pinned
    p1 = {"data": [m for m in base_payload["data"] if "nano" not in m["id"]]}
    snap1 = parse_openrouter_models_payload(p1)
    runner = lambda _nid, _e, samples, _p: [{"output": sp.output_payload, "latency_ms": 250.0} for sp in samples]

    _, a1 = analyze_model_routing(wf, stats, traces, provider="openrouter", catalog_snapshot=snap1, db_path=db, shadow_runner=runner, now_utc=now, return_audit=True)
    assert a1.decisions[0].selected_canonical_slug == "zenith/balanced-4b-2026-02"
    assert a1.decisions[0].pin_action == "created"

    # Introduce a challenger only 5% cheaper -> HYSTERESIS HOLDS pinned model!
    p_5pct = json.loads(json.dumps(p1))
    p_5pct["data"].append({
        "id": "acme/minor-5pct", "canonical_slug": "acme/minor-5pct", "context_length": 64000,
        "pricing": {"prompt": "0.000000285", "completion": "0.000000855"}, "supported_parameters": ["response_format"],
    })
    _, a2 = analyze_model_routing(wf, stats, traces, provider="openrouter", catalog_snapshot=parse_openrouter_models_payload(p_5pct), db_path=db, shadow_runner=runner, now_utc=now, return_audit=True)
    assert a2.decisions[0].selected_canonical_slug == "zenith/balanced-4b-2026-02"
    assert a2.decisions[0].pin_action == "held"

    # Introduce challenger >= 25% cheaper passing 0-flip gate -> SWITCHES!
    snap_switch = parse_openrouter_models_payload(_synthetic_openrouter_payload((now + timedelta(days=5)).isoformat()))
    _, a3 = analyze_model_routing(wf, stats, traces, provider="openrouter", catalog_snapshot=snap_switch, db_path=db, shadow_runner=runner, now_utc=now, return_audit=True)
    assert a3.decisions[0].selected_canonical_slug == "acme/nova-nano-2026-01"
    assert a3.decisions[0].pin_action == "switched_margin"

    # Set expiration within 7 days on pinned nano -> IMMEDIATELY EVICTED!
    p_exp = json.loads(json.dumps(_synthetic_openrouter_payload((now + timedelta(days=5)).isoformat())))
    for m in p_exp["data"]:
        if "nano" in m["id"]:
            m["expiration_date"] = (now + timedelta(days=7)).isoformat()
    _, a4 = analyze_model_routing(wf, stats, traces, provider="openrouter", catalog_snapshot=parse_openrouter_models_payload(p_exp), db_path=db, shadow_runner=runner, now_utc=now, return_audit=True)
    assert a4.decisions[0].selected_canonical_slug == "zenith/balanced-4b-2026-02"
    assert a4.decisions[0].pin_action == "evicted_deprecated"


def test_zero_double_counting_proxy_cascade_and_mcp_loop(tmp_path: Path) -> None:
    now = datetime(2026, 12, 16, tzinfo=timezone.utc)
    snap = parse_openrouter_models_payload(_synthetic_openrouter_payload((datetime.now(timezone.utc) + timedelta(days=5)).isoformat()))
    wf = _workflow()
    # Add large dead RAG block on traces so Engine 7 trims tokens BEFORE Engine 2 runs
    traces = []
    dead_rag = " ".join(f"unreferenced_chunk_{k}" for k in range(260))
    for i in range(15):
        traces.append(ExecutionTrace(
            trace_id=f"dc_{i}",
            workflow_id="synth_wf",
            spans=[SpanRecord(
                span_id=f"sp_{i}",
                node_id="extract_step",
                model_id="acme/nova-pro-2026-01",
                latency_ms=700.0,
                prompt_tokens=900,
                completion_tokens=90,
                cost_usd=0.00585,
                messages=[
                    {"role": "system", "content": "Extract invoice JSON strictly."},
                    {"role": "user", "content": f"RAG Context:\n{dead_rag}\n\nUser input INV-{i}"},
                ],
                output_payload={"approved": True, "tier": "standard"},
            )],
        ))
    stats = correlate_static_and_runtime(wf, traces)
    plan = OptimizationOrchestrator().build_plan(
        wf, stats, traces, provider="openrouter", use_llm_reasoning=False, catalog_snapshot=snap, routing_db_path=tmp_path / "orch.sqlite3"
    )
    assert plan.routing_audit is not None
    assert plan.summary["routing_catalog_hash"] == snap.catalog_hash
    # Combined 1k savings can NEVER exceed 100% of baseline workflow cost
    base_1k = 0.00585 * 1000.0
    assert plan.summary["estimated_savings_usd_per_1k_runs"] <= base_1k

    # Proxy test: live /v1/models, pinned lookup & 1-hop cascade escalation on bad JSON
    calls: List[str] = []

    class _CascadeMockProvider(BaseLLMProvider):
        provider_name = "openrouter"

        def health_status(self) -> Dict[str, Any]:
            return {"provider": "openrouter", "status": "ok"}

        async def complete(self, request: LLMRequest) -> LLMResponse:
            calls.append(str(request.model))
            if "nano" in str(request.model):
                return LLMResponse(content="not-json", model=str(request.model), provider="openrouter", usage=UsageMetrics(prompt_tokens=50, completion_tokens=5, total_tokens=55, estimated_cost_usd=0.00001))
            return LLMResponse(content='{"approved": true}', model=str(request.model), provider="openrouter", usage=UsageMetrics(prompt_tokens=50, completion_tokens=15, total_tokens=65, estimated_cost_usd=0.0002))

    # Populate SQLite catalog cache + pin for node "extract_step"
    db_p = tmp_path / "proxy.sqlite3"
    cli = OpenRouterCatalogClient(db_p)
    cli._conn.execute("INSERT OR REPLACE INTO awo_model_catalog_cache VALUES (?, ?, ?, ?, ?)", ("openrouter", now.timestamp(), 86400, snap.catalog_hash, snap.model_dump_json()))
    cli._conn.commit()
    cli.close()

    from awo.optimizers.routing_ledger import ModelRoutingLedger
    from awo.optimizers.routing_models import CascadePolicySpec
    led = ModelRoutingLedger(db_p)
    led._save_pin(
        # save a direct pin with cascade escalation to zenith/mid-14b-2026
        pin_rec := __import__("awo.optimizers.routing_models", fromlist=["RoutingPinRecord"]).RoutingPinRecord(
            workflow_hash="wf_proxy",
            node_id="extract_step",
            policy_hash="pol_1",
            pinned_canonical_slug="acme/nova-nano-2026-01",
            pinned_model_id="acme/nova-nano-2026",
            fallback_slugs=["zenith/balanced-4b-2026"],
            cascade_policy=CascadePolicySpec(enabled=True, fast_model_slug="acme/nova-nano-2026-01", fast_model_id="acme/nova-nano-2026", escalate_model_slug="zenith/mid-14b-2026-03", escalate_model_id="zenith/mid-14b-2026"),
            catalog_hash=snap.catalog_hash,
            pinned_cost_per_1k_usd=0.1,
            pin_action="created",
        ),
        prev_slug=None,
        detail={},
    )
    led.close()

    cfg = AWOSettings(llm_provider="openrouter", sqlite_db_path=db_p, routing_catalog_ttl_seconds=86400)
    app = create_proxy_app(settings=cfg, provider=_CascadeMockProvider())
    client = TestClient(app)
    try:
        mods = client.get("/v1/models").json()["data"]
        assert any(m["id"] == "acme/nova-nano-2026" for m in mods)
        resp = client.post(
            "/v1/chat/completions",
            json={"model": "acme/nova-pro-2026", "messages": [{"role": "user", "content": "Check invoice"}], "response_format": {"type": "json_object"}},
            headers={"X-AWO-Workflow": "wf_proxy", "X-AWO-Node-Id": "extract_step"},
        )
        assert resp.status_code == 200
        assert calls == ["acme/nova-nano-2026", "zenith/mid-14b-2026"]
        assert resp.headers["x-awo-cascade-escalated"] == "true"
        assert resp.json()["awo_metadata"]["cascade_escalated"] is True
    finally:
        app.state.router.close()
        app.state.cache.close()
        app.state.ledger.close()

    # MCP directive IP check + codemod application
    for c in plan.candidates:
        if c.dimension == "model_routing":
            d = translate_candidate_to_directive(c)
            assert contains_forbidden_ip_terms(json.dumps(d)) == []
    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    (repo_dir / "wf.py").write_text('def extract_step():\n    return call(model="acme/nova-pro-2026-01")\n', encoding="utf-8")
    cm = apply_codemods_to_repo(repo_dir, [sp for c in plan.candidates if c.dimension == "model_routing" for sp in c.codemod_specs])
    assert cm and cm[0].modified and "acme/nova-nano-2026" in cm[0].modified_source


def test_mcp_sandbox_routing_pin_ts_and_multi_archetypes(tmp_path: Path, monkeypatch) -> None:
    """Prove Black-Box MCP Wave 2 confirmed pin + TS Vercel AI SDK + offline cold-start."""
    monkeypatch.setenv("AWO_SKIP_DOTENV", "1")
    monkeypatch.setenv("LLM_PROVIDER", "groq")
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    # 1. Multi-archetype TS Vercel AI SDK + LangGraph-like offline cold-start
    from awo.codemods.ts_codemod import apply_ts_codemods
    from awo.ingestion.ts_parser import scan_ts_file
    ts_p = tmp_path / "agent.ts"
    ts_p.write_text('import { generateText } from "ai";\nconst r = await generateText({ model: "openai/gpt-4o", system: "Classify support ticket category JSON.", prompt: input });\n', encoding="utf-8")
    nodes, edges, _ = scan_ts_file(ts_p, "agent.ts")
    assert nodes
    ts_wf = WorkflowGraph(workflow_id="ts_wf", name="ts_wf", nodes=nodes, edges=edges)
    snap = parse_openrouter_models_payload(_synthetic_openrouter_payload("2099-01-01T00:00:00Z"))
    cands = analyze_model_routing(ts_wf, correlate_static_and_runtime(ts_wf, []), [], provider="openrouter", catalog_snapshot=snap, db_path=tmp_path / "ts.sqlite3")
    assert cands and cands[0].requires_shadow_validation is True
    ts_cm = apply_ts_codemods(ts_p.read_text(encoding="utf-8"), cands[0].codemod_specs, file_path="agent.ts")
    assert ts_cm.modified and ts_cm.syntax_valid

    # 2. MCP loop Wave verification persists routing pin
    from awo.mcp.routing_probes import confirm_verified_routing_pins
    from awo.ir.models import VerificationReport
    from awo.optimizers.routing_ledger import ModelRoutingLedger
    db_mcp = tmp_path / "mcp.sqlite3"
    led = ModelRoutingLedger(db_mcp)
    from awo.optimizers.routing_models import RoutingPinRecord
    led._save_pin(RoutingPinRecord(workflow_hash="wf_m", node_id="step1", policy_hash="p", pinned_canonical_slug="acme/nova-nano-2026-01", pinned_model_id="acme/nova-nano-2026", catalog_hash="h", pinned_cost_per_1k_usd=0.2, pin_action="created"), prev_slug=None, detail={})
    led.close()
    waves = [[{"candidate_id": "route_step1", "dimension": "model_routing", "codemod_specs": [{"node_id": "step1", "canonical_slug": "acme/nova-nano-2026-01", "to_model": "acme/nova-nano-2026"}]}]]
    rep = VerificationReport(workflow_id="wf_m", candidate_ids=["route_step1"], passed=True, sample_count=15, tier0_syntax_schema_pass_rate=1.0, tier1_structural_decision_score=1.0, tier1_decision_flips=0, tier2_semantic_cosine=0.99)
    confirm_verified_routing_pins(db_mcp, "wf_m", waves, 0, rep)
    led2 = ModelRoutingLedger(db_mcp)
    pin = led2.get_latest_pin_for_node("step1")
    led2.close()
    assert pin is not None and pin.verified_samples == 15 and pin.verified_decision_flips == 0

