"""
Engine 4 Helper (`<= 250L`): Trace-Guided GEPA Prompt Evolution
(Agrawal et al., 2025 — Genetic-Pareto Reflective Evolution over Execution Traces).
"""

from __future__ import annotations

import inspect
import json
import re
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from awo.indexing.budget_packer import clip_on_line_boundary, minified_json
from awo.ir.models import ExecutionTrace


class PromptVariant(BaseModel):
    variant_id: str
    prompt_text: str
    tokens: int = 0
    eval_score: float = 0.0
    failure_coverage: float = 0.0
    generation: int = 0
    operator: str = "original"
    parents: List[str] = Field(default_factory=list)


def extract_trace_reflection_signals(
    node_id: str,
    traces: Sequence[ExecutionTrace],
    raw_prompt: str,
    required_fields: Sequence[str],
) -> Dict[str, Any]:
    """Zero-LLM-token trace diagnostic mining for reflective prompt mutation."""
    calls = 0
    error_count = 0
    retry_count = 0
    json_failures = 0
    comp_tokens: List[int] = []
    failure_previews: List[str] = []
    expects_json = ("json" in raw_prompt.lower()) or bool(required_fields)

    for tr in traces:
        for sp in tr.spans:
            if sp.node_id != node_id:
                continue
            calls += 1
            if sp.completion_tokens > 0:
                comp_tokens.append(int(sp.completion_tokens))
            if sp.attempt_index > 0:
                retry_count += 1
            if sp.status != "ok" or sp.error:
                error_count += 1
                if sp.error and len(failure_previews) < 4:
                    failure_previews.append(clip_on_line_boundary(str(sp.error), 180))
            if expects_json and sp.output_payload is not None and not isinstance(sp.output_payload, (dict, list)):
                s_out = str(sp.output_payload).strip()
                try:
                    parsed = json.loads(s_out)
                    if not isinstance(parsed, (dict, list)):
                        raise ValueError("not_json_container")
                except Exception:
                    json_failures += 1
                    if len(failure_previews) < 4:
                        failure_previews.append(f"non_json:{clip_on_line_boundary(s_out, 140)}")

    verbose_outliers = 0
    if len(comp_tokens) >= 4:
        med = sorted(comp_tokens)[len(comp_tokens) // 2]
        if med > 0:
            verbose_outliers = sum(1 for c in comp_tokens if c > 2 * med)

    card = clip_on_line_boundary(
        minified_json({
            "node_id": node_id,
            "calls": calls,
            "error_count": error_count,
            "retry_count": retry_count,
            "json_failures": json_failures,
            "verbose_outliers": verbose_outliers,
            "required_fields": list(required_fields)[:12],
            "sample_failures": failure_previews,
        }),
        1400,
    )
    return {
        "calls": calls,
        "error_count": error_count,
        "retry_count": retry_count,
        "json_failures": json_failures,
        "verbose_outliers": verbose_outliers,
        "signal_total": error_count + retry_count + json_failures + verbose_outliers,
        "feedback_card": card,
    }


def mutate_schema_compact(prompt: str, required_fields: Sequence[str]) -> str:
    """Compact redundant prose field explanations into terse schema listing if fields are present."""
    fields = [str(f).strip() for f in required_fields if str(f).strip()]
    if len(fields) < 2 or "```" in prompt or "\n  " in prompt:
        return prompt
    lines = prompt.splitlines()
    kept: List[str] = []
    removed = False
    for ln in lines:
        low = ln.lower()
        hits = sum(1 for f in fields if f.lower() in low)
        if hits >= 2 and re.search(r"\b(?:return|extract|include|fields?|keys?|format)\b", low) and "{" not in ln:
            removed = True
            continue
        kept.append(ln)
    if not removed:
        return prompt
    kept.append(f"JSON keys: {', '.join(fields)}.")
    return "\n".join(x for x in kept if x.strip()).strip()


def mutate_failure_guard(prompt: str, signals: Dict[str, Any]) -> str:
    """Add compact JSON/schema compliance guard when runtime traces expose parse/retry failures."""
    if signals.get("json_failures", 0) <= 0 and signals.get("error_count", 0) <= 0:
        return prompt
    low = prompt.lower()
    if "valid json only" in low or "strictly valid json" in low:
        return prompt
    return f"{prompt.rstrip()}\nReturn strictly valid JSON only."


def crossover_pareto_variants(
    parent_a: PromptVariant,
    parent_b: PromptVariant,
    raw_prompt: str,
    required_fields: Sequence[str],
    invariant_fn: Callable[[str, str, Optional[List[str]]], bool],
) -> Optional[str]:
    """Combine non-overlapping concise lines from two Pareto variants while enforcing invariants."""
    lines_a = [ln.rstrip() for ln in parent_a.prompt_text.splitlines() if ln.strip()]
    lines_b = [ln.rstrip() for ln in parent_b.prompt_text.splitlines() if ln.strip()]
    seen: set[str] = set()
    merged: List[str] = []
    for ln in (lines_a if len(lines_a) <= len(lines_b) else lines_b):
        key = ln.strip().lower()
        if key not in seen:
            seen.add(key)
            merged.append(ln)
    for ln in (lines_b if len(lines_a) <= len(lines_b) else lines_a):
        key = ln.strip().lower()
        if key not in seen and ("return strictly" in key or "json keys:" in key or "{" in ln):
            seen.add(key)
            merged.append(ln)
    cand = "\n".join(merged).strip()
    if not cand or cand in (parent_a.prompt_text, parent_b.prompt_text):
        return None
    req = list(required_fields) if required_fields else None
    return cand if invariant_fn(raw_prompt, cand, req) else None


def _pareto_frontier(pool: Sequence[PromptVariant]) -> List[PromptVariant]:
    frontier: List[PromptVariant] = []
    for a in pool:
        dom = any(
            b is not a
            and b.eval_score >= a.eval_score
            and b.tokens <= a.tokens
            and (b.eval_score > a.eval_score or b.tokens < a.tokens)
            for b in pool
        )
        if not dom:
            frontier.append(a)
    frontier.sort(key=lambda v: (-round(v.eval_score, 4), v.tokens, v.variant_id))
    return frontier


def _invoke_reflect(
    reflect_fn: Callable[..., str],
    node_id: str,
    prompt_text: str,
    signals: Dict[str, Any],
) -> str:
    try:
        sig = inspect.signature(reflect_fn)
        n_args = len([p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        if n_args >= 3:
            return str(reflect_fn(node_id, prompt_text, signals) or "").strip()
        return str(reflect_fn(node_id, prompt_text) or "").strip()
    except Exception:
        return ""


def run_gepa_evolution(
    node_id: str,
    raw_prompt: str,
    required_fields: Sequence[str],
    traces: Sequence[ExecutionTrace],
    *,
    compress_fn: Callable[[str, Optional[List[str]]], str],
    invariant_fn: Callable[[str, str, Optional[List[str]]], bool],
    token_fn: Callable[[str], int],
    reflect_fn: Optional[Callable[..., str]] = None,
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    max_generations: int = 3,
    max_llm_calls: int = 3,
) -> Tuple[str, Dict[str, Any]]:
    """Evolve prompt variants across deterministic mutations, optional trace-guided reflection, and crossover."""
    req = list(required_fields) if required_fields else None
    signals = extract_trace_reflection_signals(node_id, traces, raw_prompt, required_fields)
    orig_tok = max(1, int(token_fn(raw_prompt)))

    def _score(txt: str) -> Tuple[float, float]:
        cov = 1.0 if (signals["signal_total"] == 0 or "valid json" in txt.lower() or "json keys:" in txt.lower()) else 0.0
        if eval_fn is not None:
            try:
                return float(eval_fn(node_id, txt, signals)), cov
            except Exception:
                pass
        tok = max(1, int(token_fn(txt)))
        ratio = max(0.0, (orig_tok - tok) / orig_tok)
        return round(0.85 + 0.12 * ratio + 0.03 * cov, 4), cov

    pool: Dict[str, PromptVariant] = {}

    def _try_add(txt: str, gen: int, op: str, parents: Optional[List[str]] = None) -> None:
        clean = (txt or "").strip()
        if not clean or clean in pool:
            return
        if clean != raw_prompt and not invariant_fn(raw_prompt, clean, req):
            return
        sc, cov = _score(clean)
        pool[clean] = PromptVariant(
            variant_id=f"v_{len(pool):02d}_{op}",
            prompt_text=clean,
            tokens=int(token_fn(clean)),
            eval_score=sc,
            failure_coverage=cov,
            generation=gen,
            operator=op,
            parents=list(parents or []),
        )

    _try_add(raw_prompt, 0, "original")
    stage1 = compress_fn(raw_prompt, req)
    _try_add(stage1, 0, "stage1_structural", ["original"])
    _try_add(mutate_schema_compact(stage1, required_fields), 1, "schema_compact", ["stage1_structural"])
    _try_add(mutate_failure_guard(stage1, signals), 1, "failure_guard", ["stage1_structural"])

    llm_calls = 0
    reflected_seeds: set[str] = set()
    for gen in range(1, max(1, max_generations) + 1):
        frontier = _pareto_frontier(list(pool.values()))
        if len(frontier) >= 2:
            xover = crossover_pareto_variants(frontier[0], frontier[1], raw_prompt, required_fields, invariant_fn)
            if xover:
                _try_add(xover, gen, "pareto_crossover", [frontier[0].variant_id, frontier[1].variant_id])
        if reflect_fn is not None and llm_calls < max_llm_calls:
            seed_v = next((v for v in sorted(frontier, key=lambda x: (x.tokens, -x.eval_score)) if v.prompt_text not in reflected_seeds), None)
            skip_thresh = getattr(reflect_fn, "_skip_if_stage1_ratio", None)
            stage1_ratio = (orig_tok - int(token_fn(stage1))) / orig_tok
            # Run reflection once per unique seed if skip threshold not reached or trace failures exist
            if seed_v is not None and (skip_thresh is None or stage1_ratio < float(skip_thresh) or signals["signal_total"] > 0):
                reflected_seeds.add(seed_v.prompt_text)
                ref_txt = _invoke_reflect(reflect_fn, node_id, seed_v.prompt_text, signals)
                llm_calls += 1
                if ref_txt and (int(token_fn(ref_txt)) < seed_v.tokens or eval_fn is not None):
                    _try_add(ref_txt, gen, "trace_reflection", [seed_v.variant_id])

    frontier = _pareto_frontier(list(pool.values()))
    base_v = pool[raw_prompt]
    passing = [v for v in pool.values() if v.eval_score >= base_v.eval_score - 0.01 and (v.tokens < base_v.tokens or v.eval_score >= base_v.eval_score + 0.08)]
    winner = min(passing, key=lambda v: (v.tokens, -v.eval_score, v.variant_id)) if passing else base_v
    return winner.prompt_text, {
        "generations_run": max(1, max_generations),
        "variants_evaluated": len(pool),
        "pareto_frontier_size": len(frontier),
        "winning_operator": winner.operator,
        "eval_score_delta": round(winner.eval_score - base_v.eval_score, 4),
        "failure_signals_count": int(signals["signal_total"]),
        "feedback_card_chars": len(signals["feedback_card"]),
        "reflection_calls": llm_calls,
    }
