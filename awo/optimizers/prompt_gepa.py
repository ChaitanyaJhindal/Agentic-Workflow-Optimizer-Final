"""
Engine 4 Helper (`<= 270L`): Multi-Objective Trace-Guided GEPA Prompt Evolution
(Agrawal et al., 2025/2026 — Genetic-Pareto Reflective Evolution over Execution Traces).
Coordinates variant pool initialization, evolutionary crossover, section-chunked reflection,
and decoupled Pareto / ordinal winner selection.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from awo.optimizers.prompt_economics import compute_kv_and_decode_cost_delta_1k
from awo.optimizers.prompt_eval import (
    PromptVariant,
    evaluate_variant_metrics,
    has_conciseness_directive,
    pareto_frontier,
    select_winning_variant,
    variant_passes_safety_gates,
)
from awo.optimizers.prompt_invariants import dedupe_ngrams_and_demos
from awo.optimizers.prompt_mutations import (
    crossover_pareto_variants,
    mutate_failure_guard,
    mutate_schema_compact,
    reflect_chunked_async,
    reflect_chunked_sync,
)
from awo.optimizers.prompt_signals import extract_trace_reflection_signals

__all__ = [
    "PromptVariant",
    "crossover_pareto_variants",
    "extract_trace_reflection_signals",
    "mutate_failure_guard",
    "mutate_schema_compact",
    "run_gepa_evolution",
    "run_gepa_evolution_async",
]


def _project_variant_cost(
    orig_tokens: int,
    cand_tokens: int,
    operator: str,
    *,
    rates: Optional[Dict[str, Any]],
    mean_prompt_tokens: float,
    mean_completion_tokens: float,
    prefix_cacheable_ratio: float,
    est_verb_out_savings: int,
) -> Tuple[float, int]:
    saved_in = orig_tokens - cand_tokens
    has_concise = operator in ("failure_guard", "trace_reflection", "pareto_crossover", "verbosity_guard")
    saved_out = est_verb_out_savings if (has_concise and est_verb_out_savings > 0) else 0
    if rates is None:
        return float(max(1, cand_tokens)) / 1000.0, saved_out
    _, new_1k, _ = compute_kv_and_decode_cost_delta_1k(
        rates,
        mean_prompt_tokens,
        mean_completion_tokens,
        saved_in,
        saved_out,
        prefix_cacheable_ratio,
    )
    return new_1k, saved_out


def _build_initial_pool(
    node_id: str,
    raw_prompt: str,
    required_fields: Sequence[str],
    signals: Dict[str, Any],
    *,
    compress_fn: Callable[[str, Optional[List[str]]], str],
    invariant_fn: Callable[[str, str, Optional[List[str]]], bool],
    token_fn: Callable[[str], int],
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]],
    rates: Optional[Dict[str, Any]],
    mean_prompt_tokens: float,
    mean_completion_tokens: float,
    prefix_cacheable_ratio: float,
    verbosity_eligible: bool,
    est_verb_out_savings: int,
    target_output_tokens: int = 0,
) -> Tuple[Dict[str, PromptVariant], str, int, Any]:
    req = list(required_fields) if required_fields else None
    orig_tok = max(1, int(token_fn(raw_prompt)))
    raw_has_concise = has_conciseness_directive(raw_prompt)
    pool: Dict[str, PromptVariant] = {}

    def _try_add(txt: str, gen: int, op: str, parents: Optional[List[str]] = None, struct_elims: int = 0) -> None:
        clean = (txt or "").strip()
        if not clean or clean in pool:
            return
        if not variant_passes_safety_gates(raw_prompt, clean, required_fields, signals, invariant_fn):
            return
        toks = int(token_fn(clean))
        sc, cov = evaluate_variant_metrics(
            clean,
            raw_prompt,
            signals,
            required_fields,
            structural_defects_eliminated=struct_elims,
            eval_fn=eval_fn,
            node_id=node_id,
        )
        verb_ok_var = (
            verbosity_eligible
            and has_conciseness_directive(clean)
            and (not raw_has_concise or op in ("verbosity_guard", "trace_reflection", "pareto_crossover"))
        )
        cost_1k, _ = _project_variant_cost(
            orig_tok,
            toks,
            op,
            rates=rates,
            mean_prompt_tokens=mean_prompt_tokens,
            mean_completion_tokens=mean_completion_tokens,
            prefix_cacheable_ratio=prefix_cacheable_ratio,
            est_verb_out_savings=est_verb_out_savings if verb_ok_var else 0,
        )
        pool[clean] = PromptVariant(
            variant_id=f"v_{len(pool):02d}_{op}",
            prompt_text=clean,
            tokens=toks,
            projected_cost_per_1k_usd=cost_1k,
            eval_score=sc,
            failure_coverage=cov,
            structural_defects_eliminated=struct_elims,
            all_invariants_ok=True,
            generation=gen,
            operator=op,
            parents=list(parents or []),
        )

    _try_add(raw_prompt, 0, "original")
    deduped, n_dedup = dedupe_ngrams_and_demos(raw_prompt)
    stage1 = compress_fn(raw_prompt, req)
    st1_defects = n_dedup + (1 if (deduped != raw_prompt or stage1 != raw_prompt) else 0)
    _try_add(stage1, 0, "stage1_structural", ["original"], struct_elims=st1_defects)
    _try_add(mutate_schema_compact(stage1, required_fields), 1, "schema_compact", ["stage1_structural"], struct_elims=st1_defects + 1)
    fg = mutate_failure_guard(stage1, signals, verbosity_eligible=verbosity_eligible, target_output_tokens=target_output_tokens)
    _try_add(fg, 1, "verbosity_guard" if (verbosity_eligible and has_conciseness_directive(fg)) else "failure_guard", ["stage1_structural"], struct_elims=st1_defects)
    return pool, stage1, orig_tok, _try_add


def _finalize_gepa(
    pool: Dict[str, PromptVariant],
    raw_prompt: str,
    signals: Dict[str, Any],
    *,
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]],
    max_generations: int,
    llm_calls: int,
    verbosity_eligible: bool,
) -> Tuple[str, Dict[str, Any]]:
    frontier = pareto_frontier(list(pool.values()))
    base_v = pool[raw_prompt]
    has_defects = bool(signals.get("defect_classes_observed")) or verbosity_eligible
    winner = select_winning_variant(
        list(pool.values()),
        base_v,
        eval_fn_supplied=(eval_fn is not None),
        signal_total=int(signals["signal_total"]),
        has_defects=has_defects,
    )
    verb_opt = (
        verbosity_eligible
        and winner is not base_v
        and has_conciseness_directive(winner.prompt_text)
        and (not has_conciseness_directive(raw_prompt) or winner.operator in ("verbosity_guard", "trace_reflection", "pareto_crossover"))
    )
    return winner.prompt_text, {
        "generations_run": max(1, max_generations),
        "variants_evaluated": len(pool),
        "pareto_frontier_size": len(frontier),
        "winning_operator": winner.operator,
        "eval_score_delta": round(winner.eval_score - base_v.eval_score, 4),
        "eval_grounded": (eval_fn is not None),
        "eval_mode": "execution_grounded" if eval_fn is not None else "heuristic_guard_proxy",
        "failure_signals_count": int(signals["signal_total"]),
        "defect_classes_observed": list(signals.get("defect_classes_observed") or []),
        "upstream_credit_notes": list(signals.get("upstream_credit_notes") or []),
        "structural_defects_found": int(signals.get("structural_defects") or 0),
        "structural_defects_eliminated": int(winner.structural_defects_eliminated),
        "feedback_card_chars": len(signals["feedback_card"]),
        "reflection_calls": llm_calls,
        "verbosity_optimized": verb_opt,
    }


def _prepare_reflection_seed(
    pool: Dict[str, PromptVariant],
    gen: int,
    raw_prompt: str,
    required_fields: Sequence[str],
    invariant_fn: Any,
    signals: Dict[str, Any],
    _try_add: Any,
    reflect_fn: Any,
    stage1_ratio: float,
    reflected_seeds: set[str],
    llm_calls: int,
    max_llm_calls: int,
    *,
    verbosity_eligible: bool = False,
    eval_fn_supplied: bool = False,
) -> Optional[PromptVariant]:
    frontier = pareto_frontier(list(pool.values()))
    if len(frontier) >= 2:
        xover = crossover_pareto_variants(frontier[0], frontier[1], raw_prompt, required_fields, invariant_fn, signals=signals)
        if xover:
            _try_add(xover, gen, "pareto_crossover", [frontier[0].variant_id, frontier[1].variant_id], struct_elims=max(frontier[0].structural_defects_eliminated, frontier[1].structural_defects_eliminated))
    if reflect_fn is None or llm_calls >= max_llm_calls:
        return None
    seed_v = next((v for v in sorted(frontier, key=lambda x: (x.projected_cost_per_1k_usd, x.tokens, -x.eval_score)) if v.prompt_text not in reflected_seeds), None)
    if seed_v is None:
        return None
    if getattr(reflect_fn, "_headroom_gate_enabled", False):
        if (
            not eval_fn_supplied
            and int(signals["signal_total"]) == 0
            and not verbosity_eligible
            and int(signals.get("structural_defects") or 0) == 0
            and seed_v.tokens < 120
        ):
            return None
    skip_thresh = getattr(reflect_fn, "_skip_if_stage1_ratio", None)
    if skip_thresh is None or stage1_ratio < float(skip_thresh) or int(signals["signal_total"]) > 0:
        reflected_seeds.add(seed_v.prompt_text)
        return seed_v
    return None


def run_gepa_evolution(
    node_id: str,
    raw_prompt: str,
    required_fields: Sequence[str],
    traces: Sequence[Any],
    *,
    compress_fn: Callable[[str, Optional[List[str]]], str],
    invariant_fn: Callable[[str, str, Optional[List[str]]], bool],
    token_fn: Callable[[str], int],
    reflect_fn: Optional[Callable[..., str]] = None,
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    max_generations: int = 3,
    max_llm_calls: int = 3,
    graph: Optional[Any] = None,
    declared_tools: Sequence[str] = (),
    rates: Optional[Dict[str, Any]] = None,
    mean_prompt_tokens: float = 200.0,
    mean_completion_tokens: float = 100.0,
    prefix_cacheable_ratio: float = 0.0,
    verbosity_eligible: bool = False,
    est_verb_out_savings: int = 0,
    target_output_tokens: int = 0,
    precomputed_signals: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Evolve prompt variants across structural cleanup, optional chunked reflection & Pareto crossover."""
    signals = precomputed_signals if precomputed_signals is not None else extract_trace_reflection_signals(
        node_id, traces, raw_prompt, required_fields, graph=graph, declared_tools=declared_tools,
    )
    pool, stage1, orig_tok, _try_add = _build_initial_pool(
        node_id, raw_prompt, required_fields, signals,
        compress_fn=compress_fn, invariant_fn=invariant_fn, token_fn=token_fn, eval_fn=eval_fn,
        rates=rates, mean_prompt_tokens=mean_prompt_tokens, mean_completion_tokens=mean_completion_tokens,
        prefix_cacheable_ratio=prefix_cacheable_ratio, verbosity_eligible=verbosity_eligible,
        est_verb_out_savings=est_verb_out_savings, target_output_tokens=target_output_tokens,
    )
    llm_calls, reflected_seeds = 0, set()
    stage1_ratio = (orig_tok - int(token_fn(stage1))) / orig_tok

    for gen in range(1, max(1, max_generations) + 1):
        seed_v = _prepare_reflection_seed(
            pool, gen, raw_prompt, required_fields, invariant_fn, signals, _try_add,
            reflect_fn, stage1_ratio, reflected_seeds, llm_calls, max_llm_calls,
            verbosity_eligible=verbosity_eligible, eval_fn_supplied=(eval_fn is not None),
        )
        if seed_v is not None and reflect_fn is not None:
            ref_txt, llm_calls = reflect_chunked_sync(reflect_fn, node_id, seed_v.prompt_text, signals, token_fn, llm_calls=llm_calls, max_llm_calls=max_llm_calls)
            if ref_txt and (int(token_fn(ref_txt)) < seed_v.tokens or eval_fn is not None or int(signals["signal_total"]) > 0 or (verbosity_eligible and has_conciseness_directive(ref_txt))):
                _try_add(ref_txt, gen, "trace_reflection", [seed_v.variant_id], struct_elims=max(1, seed_v.structural_defects_eliminated))

    return _finalize_gepa(pool, raw_prompt, signals, eval_fn=eval_fn, max_generations=max_generations, llm_calls=llm_calls, verbosity_eligible=verbosity_eligible)


async def run_gepa_evolution_async(
    node_id: str,
    raw_prompt: str,
    required_fields: Sequence[str],
    traces: Sequence[Any],
    *,
    compress_fn: Callable[[str, Optional[List[str]]], str],
    invariant_fn: Callable[[str, str, Optional[List[str]]], bool],
    token_fn: Callable[[str], int],
    reflect_fn: Optional[Callable[..., Any]] = None,
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    max_generations: int = 3,
    max_llm_calls: int = 3,
    graph: Optional[Any] = None,
    declared_tools: Sequence[str] = (),
    rates: Optional[Dict[str, Any]] = None,
    mean_prompt_tokens: float = 200.0,
    mean_completion_tokens: float = 100.0,
    prefix_cacheable_ratio: float = 0.0,
    verbosity_eligible: bool = False,
    est_verb_out_savings: int = 0,
    target_output_tokens: int = 0,
    precomputed_signals: Optional[Dict[str, Any]] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Async GEPA evolution supporting live FastAPI/ASGI event loops without nested `asyncio.run`."""
    signals = precomputed_signals if precomputed_signals is not None else extract_trace_reflection_signals(
        node_id, traces, raw_prompt, required_fields, graph=graph, declared_tools=declared_tools,
    )
    pool, stage1, orig_tok, _try_add = _build_initial_pool(
        node_id, raw_prompt, required_fields, signals,
        compress_fn=compress_fn, invariant_fn=invariant_fn, token_fn=token_fn, eval_fn=eval_fn,
        rates=rates, mean_prompt_tokens=mean_prompt_tokens, mean_completion_tokens=mean_completion_tokens,
        prefix_cacheable_ratio=prefix_cacheable_ratio, verbosity_eligible=verbosity_eligible,
        est_verb_out_savings=est_verb_out_savings, target_output_tokens=target_output_tokens,
    )
    llm_calls, reflected_seeds = 0, set()
    stage1_ratio = (orig_tok - int(token_fn(stage1))) / orig_tok

    for gen in range(1, max(1, max_generations) + 1):
        seed_v = _prepare_reflection_seed(
            pool, gen, raw_prompt, required_fields, invariant_fn, signals, _try_add,
            reflect_fn, stage1_ratio, reflected_seeds, llm_calls, max_llm_calls,
            verbosity_eligible=verbosity_eligible, eval_fn_supplied=(eval_fn is not None),
        )
        if seed_v is not None and reflect_fn is not None:
            ref_txt, llm_calls = await reflect_chunked_async(reflect_fn, node_id, seed_v.prompt_text, signals, token_fn, llm_calls=llm_calls, max_llm_calls=max_llm_calls)
            if ref_txt and (int(token_fn(ref_txt)) < seed_v.tokens or eval_fn is not None or int(signals["signal_total"]) > 0 or (verbosity_eligible and has_conciseness_directive(ref_txt))):
                _try_add(ref_txt, gen, "trace_reflection", [seed_v.variant_id], struct_elims=max(1, seed_v.structural_defects_eliminated))

    return _finalize_gepa(pool, raw_prompt, signals, eval_fn=eval_fn, max_generations=max_generations, llm_calls=llm_calls, verbosity_eligible=verbosity_eligible)
