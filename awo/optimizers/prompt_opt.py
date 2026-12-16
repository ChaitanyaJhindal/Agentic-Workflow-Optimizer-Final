"""
Engine 4 Coordinator (`<= 310L`): Trace-Guided GEPA Pareto Prompt Optimizer &
Invariant-Preserving Indented/Polyglot Compressor with KV-Aware & TTFT/TPOT ROI Math.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import tiktoken

from awo.config import run_coro_safely
from awo.indexing.budget_packer import minified_json
from awo.ir.models import AgentNode, ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.prompt_economics import (
    compute_kv_and_decode_cost_delta_1k,
    compute_ttft_tpot_latency_delta_pct,
    estimate_tale_decode_budget,
    is_decode_verbosity_eligible,
    resolve_model_rates,
)
from awo.optimizers.prompt_eval import PromptReflectionLedger
from awo.optimizers.prompt_gepa import run_gepa_evolution, run_gepa_evolution_async
from awo.optimizers.prompt_invariants import compress_prompt_lines, preserves_semantic_invariants
from awo.optimizers.prompt_signals import extract_trace_reflection_signals, precompute_all_node_defects
from awo.optimizers.routing_shortlist import score_deterministic_complexity
from awo.providers.base import BaseLLMProvider, LLMRequest

try:
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, len(text) // 4)


def _preserves_invariants(raw_text: str, cand_text: str, required_fields: Optional[List[str]] = None) -> bool:
    return preserves_semantic_invariants(raw_text, cand_text, required_fields)


def compress_prompt_preserving_invariants(text: str, required_fields: Optional[List[str]] = None) -> str:
    """Apply lossless/structural prompt compression while keeping code fences, indentation, slots & constraints."""
    return compress_prompt_lines(text, required_fields)


def _pick_editable_prompt(node: AgentNode) -> Tuple[str, str]:
    sys_p = (node.prompt.system_prompt or "").strip()
    if sys_p:
        return sys_p, "system_prompt"
    role_parts = [p.strip() for p in (node.prompt.role, node.prompt.goal, node.prompt.backstory) if p and p.strip()]
    if role_parts:
        return "\n".join(role_parts), "role_goal_backstory"
    usr_p = (node.prompt.user_prompt_template or "").strip()
    return (usr_p, "user_prompt_template") if usr_p else ("", "")


def _prepare_node_context(
    node: AgentNode,
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Sequence[ExecutionTrace],
    effective_prompt_tokens_by_node: Optional[Dict[str, int]],
    catalog_snapshot: Optional[Any],
    pinned_block_ids: Optional[Sequence[str]],
    all_defects: Optional[Dict[str, Dict[str, Any]]] = None,
    effective_model_by_node: Optional[Dict[str, str]] = None,
) -> Optional[Dict[str, Any]]:
    raw_prompt, surface_kind = _pick_editable_prompt(node)
    if not raw_prompt:
        return None
    orig_tokens = count_tokens(raw_prompt)
    req_fields = list(node.output_fields) + list(node.prompt.output_schema_fields)
    ns = stats.node_stats.get(node.node_id)
    mean_pt = float((effective_prompt_tokens_by_node or {}).get(node.node_id) or (ns.mean_prompt_tokens if ns and ns.mean_prompt_tokens > 0 else orig_tokens))
    mean_ct = float(ns.mean_completion_tokens if ns and ns.mean_completion_tokens > 0 else 100.0)
    r_cache = float(ns.prefix_cacheable_ratio if ns else 0.0)
    obs_lat = float(ns.mean_latency_ms if ns else 0.0)
    eff_model = (effective_model_by_node or {}).get(node.node_id) or node.model.model_id or "openai/gpt-oss-120b"
    rates = resolve_model_rates(eff_model, node.model.provider, catalog_snapshot)
    pre_sig = extract_trace_reflection_signals(
        node.node_id, traces, raw_prompt, req_fields,
        graph=graph, declared_tools=[t.name for t in node.tools], precomputed_all_defects=all_defects,
    )
    verb_ok, verb_reason = is_decode_verbosity_eligible(node, stats, pre_sig, rates, effective_model_id=eff_model)
    if orig_tokens < 12 and not verb_ok and int(pre_sig["signal_total"]) == 0:
        return None
    pin_set = set(pinned_block_ids or ())
    is_pinned = any(p == node.node_id or p == f"prefix:{node.node_id}" or p.startswith(f"{node.node_id}:") for p in pin_set)
    if is_pinned and int(pre_sig["signal_total"]) == 0:
        return None
    comp_score, _ = score_deterministic_complexity(node, stats)
    target_out_tok, est_verb_out = estimate_tale_decode_budget(mean_ct, comp_score, p95_completion_tokens=int(pre_sig.get("p95_completion_tokens") or 0)) if verb_ok else (0, 0)
    pre_sig["target_model"] = eff_model
    pre_sig["verbosity_eligible"] = verb_ok
    return {
        "raw_prompt": raw_prompt, "surface_kind": surface_kind, "orig_tokens": orig_tokens,
        "req_fields": req_fields, "mean_pt": mean_pt, "mean_ct": mean_ct, "r_cache": r_cache,
        "obs_lat": obs_lat, "rates": rates, "verb_ok": verb_ok, "verb_reason": verb_reason,
        "est_verb_out": est_verb_out, "target_out_tokens": target_out_tok, "pinned": is_pinned,
        "eff_model": eff_model, "signals": pre_sig,
    }


def _emit_node_candidate(node: AgentNode, opt_prompt: str, gepa_meta: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[OptimizationCandidate]:
    raw_prompt, orig_tokens = ctx["raw_prompt"], int(ctx["orig_tokens"])
    new_tokens = count_tokens(opt_prompt)
    if ctx["pinned"] and new_tokens < orig_tokens:
        return None
    saved_tokens = orig_tokens - new_tokens
    quality_gain = float(gepa_meta.get("eval_score_delta") or 0.0)
    verb_used = bool(gepa_meta.get("verbosity_optimized"))
    saved_out = int(ctx["est_verb_out"]) if verb_used else 0
    if (saved_tokens < 4 and saved_out == 0 and quality_gain < 0.08) or opt_prompt == raw_prompt:
        return None

    rates = ctx["rates"]
    base_1k, new_1k, sav_1k = compute_kv_and_decode_cost_delta_1k(rates, ctx["mean_pt"], ctx["mean_ct"], saved_tokens, saved_out, ctx["r_cache"])
    lat_pct, lat_info = compute_ttft_tpot_latency_delta_pct(rates, ctx["mean_pt"], ctx["mean_ct"], saved_tokens, saved_out, ctx["r_cache"], ctx["obs_lat"])
    tok_pct = round(((saved_tokens + saved_out) / max(1.0, ctx["mean_pt"] + ctx["mean_ct"])) * 100.0, 2)
    cost_pct = round(((base_1k - new_1k) / base_1k) * 100.0, 2) if base_1k > 0 else tok_pct
    win_op = str(gepa_meta.get("winning_operator") or "")
    conf = 0.88 if gepa_meta.get("eval_grounded") else (0.86 if win_op in ("stage1_structural", "schema_compact") else 0.74)

    p_forensics = node.metadata.get("prompt_forensics") or {}
    spec: Dict[str, Any] = {
        "type": "prompt_rewrite",
        "node_id": node.node_id,
        "node_aliases": sorted({a for a in (node.node_id, node.label) if a}),
        "source_file": node.source_file,
        "surface_kind": ctx["surface_kind"],
        "original_prompt": raw_prompt,
        "optimized_prompt": opt_prompt,
    }
    for k in ("prompt_key_path", "statement_start", "statement_end"):
        if k in p_forensics:
            spec[k] = p_forensics[k]
    if p_forensics.get("format"):
        spec["file_format"] = p_forensics["format"]

    return OptimizationCandidate(
        candidate_id=f"prompt_opt_{node.node_id}",
        dimension="prompt_optimization",
        title=f"Optimize prompt on '{node.node_id}' ({orig_tokens}->{new_tokens} in tok)",
        description=f"Multi-objective prompt evolution reduced input {orig_tokens}->{new_tokens} tokens (KV cache ratio {ctx['r_cache']:.2f}, verbosity={verb_used}) preserving all slots & invariants.",
        target_nodes=[node.node_id],
        estimated_latency_reduction_pct=lat_pct,
        estimated_token_reduction_pct=tok_pct,
        estimated_cost_reduction_pct=cost_pct,
        estimated_savings_usd_per_1k_runs=round(sav_1k, 6),
        confidence=conf,
        risk_level="low",
        requires_shadow_validation=True,
        codemod_specs=[spec],
        evidence={
            "original_tokens": orig_tokens, "optimized_tokens": new_tokens, "tokens_saved_per_call": saved_tokens,
            "estimated_output_tokens_saved": saved_out, "kv_cache_ratio": round(ctx["r_cache"], 3),
            "pricing_source": rates.get("pricing_source"), "ttft_tpot_breakdown": lat_info,
            "verbosity_gate_reason": ctx["verb_reason"], "causal_pin_protected": ctx["pinned"],
            "eval_grounded": bool(gepa_meta.get("eval_grounded")),
            "decode_savings_source": "tale_complexity_budget" if saved_out > 0 else "none",
            "target_model_checked": ctx["eff_model"],
            "optimized_prompt_preview": opt_prompt[:180], "gepa": gepa_meta,
        },
    )


def analyze_prompt_optimization(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    reflect_fn: Optional[Callable[..., str]] = None,
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    max_generations: int = 3,
    effective_prompt_tokens_by_node: Optional[Dict[str, int]] = None,
    catalog_snapshot: Optional[Any] = None,
    pinned_block_ids: Optional[Sequence[str]] = None,
    effective_model_by_node: Optional[Dict[str, str]] = None,
) -> List[OptimizationCandidate]:
    """Optimize prompts via polyglot cleanup, Task/TextGrad attribution, KV/decode economics & GEPA."""
    candidates: List[OptimizationCandidate] = []
    tr_list = list(traces or [])
    all_defects = precompute_all_node_defects(graph, tr_list)
    for node in graph.nodes:
        ctx = _prepare_node_context(
            node, graph, stats, tr_list, effective_prompt_tokens_by_node,
            catalog_snapshot, pinned_block_ids, all_defects, effective_model_by_node,
        )
        if ctx is None:
            continue
        opt_prompt, gepa_meta = run_gepa_evolution(
            node.node_id, ctx["raw_prompt"], ctx["req_fields"], tr_list,
            compress_fn=compress_prompt_preserving_invariants, invariant_fn=_preserves_invariants,
            token_fn=count_tokens, reflect_fn=reflect_fn, eval_fn=eval_fn, max_generations=max_generations,
            graph=graph, declared_tools=[t.name for t in node.tools], rates=ctx["rates"],
            mean_prompt_tokens=ctx["mean_pt"], mean_completion_tokens=ctx["mean_ct"],
            prefix_cacheable_ratio=ctx["r_cache"], verbosity_eligible=ctx["verb_ok"],
            est_verb_out_savings=ctx["est_verb_out"], target_output_tokens=ctx["target_out_tokens"],
            precomputed_signals=ctx["signals"],
        )
        cand = _emit_node_candidate(node, opt_prompt, gepa_meta, ctx)
        if cand is not None:
            candidates.append(cand)
    return candidates


async def analyze_prompt_optimization_async(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    reflect_fn: Optional[Callable[..., Any]] = None,
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    max_generations: int = 3,
    effective_prompt_tokens_by_node: Optional[Dict[str, int]] = None,
    catalog_snapshot: Optional[Any] = None,
    pinned_block_ids: Optional[Sequence[str]] = None,
    effective_model_by_node: Optional[Dict[str, str]] = None,
) -> List[OptimizationCandidate]:
    """Async entrypoint executing reflection directly on an active FastAPI ASGI event loop."""
    candidates: List[OptimizationCandidate] = []
    tr_list = list(traces or [])
    all_defects = precompute_all_node_defects(graph, tr_list)
    for node in graph.nodes:
        ctx = _prepare_node_context(
            node, graph, stats, tr_list, effective_prompt_tokens_by_node,
            catalog_snapshot, pinned_block_ids, all_defects, effective_model_by_node,
        )
        if ctx is None:
            continue
        opt_prompt, gepa_meta = await run_gepa_evolution_async(
            node.node_id, ctx["raw_prompt"], ctx["req_fields"], tr_list,
            compress_fn=compress_prompt_preserving_invariants, invariant_fn=_preserves_invariants,
            token_fn=count_tokens, reflect_fn=reflect_fn, eval_fn=eval_fn, max_generations=max_generations,
            graph=graph, declared_tools=[t.name for t in node.tools], rates=ctx["rates"],
            mean_prompt_tokens=ctx["mean_pt"], mean_completion_tokens=ctx["mean_ct"],
            prefix_cacheable_ratio=ctx["r_cache"], verbosity_eligible=ctx["verb_ok"],
            est_verb_out_savings=ctx["est_verb_out"], target_output_tokens=ctx["target_out_tokens"],
            precomputed_signals=ctx["signals"],
        )
        cand = _emit_node_candidate(node, opt_prompt, gepa_meta, ctx)
        if cand is not None:
            candidates.append(cand)
    return candidates


def _select_primary_axis(sig: Optional[Dict[str, Any]]) -> str:
    if not sig:
        return "compress_prose"
    if sig.get("tool_call_failures", 0) > 0:
        return "fix_tool_errors"
    if sig.get("code_sandbox_failures", 0) > 0:
        return "fix_code_errors"
    if sig.get("json_failures", 0) > 0:
        return "fix_json_format"
    if sig.get("upstream_credit_notes"):
        return "fix_upstream_contract"
    if sig.get("verbosity_eligible"):
        return "reduce_decode_verbosity"
    return "compress_prose"


def _reflection_request(node_id: str, prompt_text: str, tok_est: int, feedback_signals: Optional[Dict[str, Any]], model: Optional[str]) -> LLMRequest:
    axis = _select_primary_axis(feedback_signals)
    payload: Dict[str, Any] = {"node_id": node_id, "primary_axis": axis, "prompt": prompt_text}
    if feedback_signals:
        if feedback_signals.get("target_model"):
            payload["target_model"] = feedback_signals["target_model"]
        if feedback_signals.get("feedback_card"):
            payload["trace_feedback"] = feedback_signals["feedback_card"]
        if feedback_signals.get("sample_entities"):
            payload["forbidden_trace_entities"] = list(feedback_signals["sample_entities"])[:8]
        if feedback_signals.get("other_section_headings"):
            payload["other_section_headings"] = list(feedback_signals["other_section_headings"])[:8]
    return LLMRequest(
        messages=[
            {"role": "system", "content": "Refine the prompt along `primary_axis` only without adding meta-instruction fluff. Keep EVERY template slot, XML tag, number, enum, and rule polarity intact. Never copy `forbidden_trace_entities`. Return JSON: {\"prompt\": str}."},
            {"role": "user", "content": minified_json(payload)},
        ],
        model=model,
        temperature=0.0,
        max_tokens=min(8192, max(2048, int(tok_est * 1.4) + 512)),
        response_format={"type": "json_object"},
    )


def build_async_openrouter_reflect_fn(
    provider: BaseLLMProvider,
    *,
    model: Optional[str] = None,
    skip_if_stage1_ratio: float = 0.30,
    cache_ledger: Optional[PromptReflectionLedger] = None,
    db_path: Optional[Path | str] = None,
) -> Callable[..., Any]:
    """Async reflector scaling `max_tokens` dynamically with WAL SQLite reproducibility caching."""
    ledger = cache_ledger or (PromptReflectionLedger(db_path) if db_path is not None else None)
    model_key = str(model or getattr(provider, "provider_name", "default"))

    async def _reflect(node_id: str, precompressed_prompt: str, feedback_signals: Optional[Dict[str, Any]] = None) -> str:
        tok_est = count_tokens(precompressed_prompt)
        if tok_est < 60:
            return precompressed_prompt
        if ledger is not None:
            hit = ledger.get(precompressed_prompt, feedback_signals, model_key)
            if hit:
                return hit
        try:
            resp = await provider.complete(_reflection_request(node_id, precompressed_prompt, tok_est, feedback_signals, model))
            out = str(json.loads(resp.content.strip()).get("prompt") or precompressed_prompt)
            if ledger is not None and out:
                ledger.put(precompressed_prompt, feedback_signals, model_key, out, {"node_id": node_id, "tok_est": tok_est})
            return out
        except Exception:
            return precompressed_prompt

    setattr(_reflect, "_skip_if_stage1_ratio", float(skip_if_stage1_ratio))
    setattr(_reflect, "_headroom_gate_enabled", True)
    return _reflect


def build_openrouter_reflect_fn(
    provider: BaseLLMProvider,
    *,
    model: Optional[str] = None,
    skip_if_stage1_ratio: float = 0.30,
    cache_ledger: Optional[PromptReflectionLedger] = None,
    db_path: Optional[Path | str] = None,
) -> Callable[..., str]:
    """Synchronous loop-safe reflector (scales `max_tokens` dynamically + caches in WAL SQLite)."""
    async_fn = build_async_openrouter_reflect_fn(provider, model=model, skip_if_stage1_ratio=skip_if_stage1_ratio, cache_ledger=cache_ledger, db_path=db_path)

    def _reflect(node_id: str, precompressed_prompt: str, feedback_signals: Optional[Dict[str, Any]] = None) -> str:
        try:
            return str(run_coro_safely(async_fn(node_id, precompressed_prompt, feedback_signals)))
        except Exception:
            return precompressed_prompt

    setattr(_reflect, "_skip_if_stage1_ratio", float(skip_if_stage1_ratio))
    setattr(_reflect, "_headroom_gate_enabled", True)
    return _reflect
