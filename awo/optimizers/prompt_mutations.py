"""
Engine 4 Mutation & Chunked Reflection Operators (`<= 210L`):
Split cleanly from `prompt_gepa.py` so every AWO file stays strictly `<= 350` lines.
Implements non-destructive schema compaction, task-matched failure/verbosity guards,
Pareto crossover, and section-chunked reflection for prompts > 1,800 tokens.
"""

from __future__ import annotations

import inspect
import re
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence, Tuple

from awo.optimizers.prompt_eval import PromptVariant, has_conciseness_directive, variant_passes_safety_gates
from awo.optimizers.prompt_invariants import (
    extract_numeric_thresholds,
    extract_quoted_enums,
    preserves_semantic_invariants,
    tokenize_prompt_structure,
)

SECTION_CHUNK_THRESHOLD_TOKENS = 1800
MAX_CHUNKS_PER_PASS_BOUND = 3


def mutate_schema_compact(prompt: str, required_fields: Sequence[str]) -> str:
    """Compact pure prose field restatements ONLY when free of numbers, enums, braces & slots."""
    fields = [str(f).strip() for f in required_fields if str(f).strip()]
    if len(fields) < 2 or "```" in prompt or "~~~" in prompt:
        return prompt
    lines = prompt.splitlines()
    kept: List[str] = []
    removed = False
    for ln in lines:
        low = ln.lower()
        hits = sum(1 for f in fields if f.lower() in low)
        has_guarded_detail = (
            bool(extract_numeric_thresholds(ln))
            or bool(extract_quoted_enums(ln))
            or "enum" in low
            or "|" in ln
            or "{" in ln
        )
        if hits >= 2 and not has_guarded_detail and re.search(r"\b(?:return|extract|include|fields?|keys?|format)\b", low):
            removed = True
            continue
        kept.append(ln)
    if not removed:
        return prompt
    if "json keys:" not in prompt.lower():
        kept.append(f"JSON keys: {', '.join(fields)}.")
    cand = "\n".join(x for x in kept if x.strip()).strip()
    return cand if preserves_semantic_invariants(prompt, cand, fields) else prompt


def mutate_failure_guard(
    prompt: str,
    signals: Dict[str, Any],
    *,
    verbosity_eligible: bool = False,
    target_output_tokens: int = 0,
) -> str:
    """Add compact task-matched repair/conciseness guards without injecting JSON rules into non-JSON tasks."""
    low = prompt.lower()
    additions: List[str] = []
    if signals.get("json_failures", 0) > 0 and "valid json" not in low:
        additions.append("Return strictly valid JSON matching required schema keys.")
    if signals.get("tool_call_failures", 0) > 0 and "exact declared tool" not in low:
        additions.append("Emit exact declared tool names with valid JSON argument objects matching schemas.")
    if signals.get("code_sandbox_failures", 0) > 0 and "verify syntax" not in low:
        additions.append("Verify syntax, imports, and referenced variables before emitting final code or query.")
    credit_notes = signals.get("upstream_credit_notes") or []
    if credit_notes and "required downstream" not in low:
        fields: List[str] = []
        for note in credit_notes:
            for f in (note.get("shared_fields") or []):
                if f not in fields:
                    fields.append(str(f))
        if fields:
            additions.append(f"Ensure output supplies unambiguous values required downstream: {', '.join(fields[:6])}.")
        else:
            additions.append("Ensure output supplies unambiguous values required by downstream validators.")
    if verbosity_eligible and not has_conciseness_directive(prompt):
        if target_output_tokens > 0:
            additions.append(f"Be concise (target <= {int(target_output_tokens)} tokens); output only required result fields/answers without extraneous commentary.")
        else:
            additions.append("Be concise; output only required result fields/answers without extraneous commentary.")
    if not additions:
        return prompt
    return f"{prompt.rstrip()}\n" + "\n".join(additions)


def crossover_pareto_variants(
    parent_a: PromptVariant,
    parent_b: PromptVariant,
    raw_prompt: str,
    required_fields: Sequence[str],
    invariant_fn: Callable[[str, str, Optional[List[str]]], bool],
    *,
    signals: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    """Combine non-overlapping concise lines from two Pareto variants while enforcing safety gates."""
    lines_a = [ln.rstrip() for ln in parent_a.prompt_text.splitlines() if ln.strip()]
    lines_b = [ln.rstrip() for ln in parent_b.prompt_text.splitlines() if ln.strip()]
    seen: set[str] = set()
    merged: List[str] = []
    short_l, long_l = (lines_a, lines_b) if len(lines_a) <= len(lines_b) else (lines_b, lines_a)
    for ln in short_l:
        key = ln.strip().lower()
        if key not in seen:
            seen.add(key)
            merged.append(ln)
    guard_keys = (
        "return strictly", "json keys:", "emit exact declared tool", "verify syntax",
        "ensure output supplies", "be concise;", "{", "{{", "${",
    )
    for ln in long_l:
        key = ln.strip().lower()
        if key not in seen and any(gk in key for gk in guard_keys):
            seen.add(key)
            merged.append(ln)
    cand = "\n".join(merged).strip()
    if not cand or cand in (parent_a.prompt_text, parent_b.prompt_text):
        return None
    ok = variant_passes_safety_gates(raw_prompt, cand, required_fields, signals or {}, invariant_fn)
    return cand if ok else None


def invoke_reflect(reflect_fn: Callable[..., str], node_id: str, prompt_text: str, signals: Dict[str, Any]) -> str:
    try:
        sig = inspect.signature(reflect_fn)
        n_args = len([p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        return str((reflect_fn(node_id, prompt_text, signals) if n_args >= 3 else reflect_fn(node_id, prompt_text)) or "").strip()
    except Exception:
        return ""


async def invoke_reflect_async(reflect_fn: Callable[..., Any], node_id: str, prompt_text: str, signals: Dict[str, Any]) -> str:
    try:
        sig = inspect.signature(reflect_fn)
        n_args = len([p for p in sig.parameters.values() if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
        res = reflect_fn(node_id, prompt_text, signals) if n_args >= 3 else reflect_fn(node_id, prompt_text)
        if inspect.isawaitable(res):
            res = await res  # type: ignore[assignment]
        return str(res or "").strip()
    except Exception:
        return ""


def _select_chunk_targets(prompt_text: str) -> Tuple[List[Any], List[int]]:
    secs = tokenize_prompt_structure(prompt_text)
    candidates = [
        (idx, sec) for idx, sec in enumerate(secs)
        if sec.kind in ("prose", "demonstration") and sec.tokens_est >= 32
    ]
    candidates.sort(key=lambda item: (-item[1].tokens_est, item[0]))
    return secs, [idx for idx, _ in candidates[:MAX_CHUNKS_PER_PASS_BOUND]]


def reflect_chunked_sync(
    reflect_fn: Callable[..., str],
    node_id: str,
    seed_prompt: str,
    signals: Dict[str, Any],
    token_fn: Callable[[str], int],
    *,
    llm_calls: int,
    max_llm_calls: int,
) -> Tuple[str, int]:
    if int(token_fn(seed_prompt)) <= SECTION_CHUNK_THRESHOLD_TOKENS:
        return invoke_reflect(reflect_fn, node_id, seed_prompt, signals), llm_calls + 1
    secs, targets = _select_chunk_targets(seed_prompt)
    if not targets:
        return invoke_reflect(reflect_fn, node_id, seed_prompt, signals), llm_calls + 1
    out_texts = [s.text for s in secs]
    for idx in targets:
        if llm_calls >= max_llm_calls:
            break
        other_headings = [s.heading or s.section_id for i, s in enumerate(secs) if i != idx and (s.heading or s.kind == "prose")][:8]
        chunk_sig = {**signals, "other_section_headings": other_headings}
        res = invoke_reflect(reflect_fn, node_id, secs[idx].text, chunk_sig)
        llm_calls += 1
        if res and preserves_semantic_invariants(secs[idx].text, res, signals.get("required_fields")):
            out_texts[idx] = res
    return "\n\n".join(out_texts).strip(), llm_calls


async def reflect_chunked_async(
    reflect_fn: Callable[..., Awaitable[str] | str],
    node_id: str,
    seed_prompt: str,
    signals: Dict[str, Any],
    token_fn: Callable[[str], int],
    *,
    llm_calls: int,
    max_llm_calls: int,
) -> Tuple[str, int]:
    if int(token_fn(seed_prompt)) <= SECTION_CHUNK_THRESHOLD_TOKENS:
        return await invoke_reflect_async(reflect_fn, node_id, seed_prompt, signals), llm_calls + 1
    secs, targets = _select_chunk_targets(seed_prompt)
    if not targets:
        return await invoke_reflect_async(reflect_fn, node_id, seed_prompt, signals), llm_calls + 1
    out_texts = [s.text for s in secs]
    for idx in targets:
        if llm_calls >= max_llm_calls:
            break
        other_headings = [s.heading or s.section_id for i, s in enumerate(secs) if i != idx and (s.heading or s.kind == "prose")][:8]
        chunk_sig = {**signals, "other_section_headings": other_headings}
        res = await invoke_reflect_async(reflect_fn, node_id, secs[idx].text, chunk_sig)
        llm_calls += 1
        if res and preserves_semantic_invariants(secs[idx].text, res, signals.get("required_fields")):
            out_texts[idx] = res
    return "\n\n".join(out_texts).strip(), llm_calls
