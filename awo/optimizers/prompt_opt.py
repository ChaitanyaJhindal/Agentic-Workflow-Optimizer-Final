"""
Engine 4: GEPA-Lite Reflective Prompt Optimizer & Invariant-Preserving Structural Compressor.
Measures exact token reduction with `tiktoken` while protecting JSON schema keys & constraints.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, List, Optional, Tuple

import tiktoken

from awo.config import run_coro_safely
from awo.indexing.budget_packer import minified_json
from awo.ir.models import ExecutionTrace, OptimizationCandidate, WorkflowGraph, WorkflowStats
from awo.optimizers.prompt_gepa import run_gepa_evolution
from awo.providers.base import BaseLLMProvider, LLMRequest, estimate_cost_usd

try:
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:
    _ENC = None

_FILLER_PHRASES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:please\s+)?ensure\s+that\s+you\s+carefully\s+", re.IGNORECASE), ""),
    (re.compile(r"\bplease\s+note\s+that\s+", re.IGNORECASE), ""),
    (re.compile(r"\byou\s+are\s+an?\s+expert\s+AI\s+assistant\s+(?:designed|tasked)\s+to\s+", re.IGNORECASE), "Role: "),
    (re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bmake\s+sure\s+(?:that\s+)?(?:you\s+)?", re.IGNORECASE), ""),
    (re.compile(r"\bit\s+is\s+(?:very\s+)?important\s+to\s+", re.IGNORECASE), ""),
    (re.compile(r"\bkindly\s+", re.IGNORECASE), ""),
    (re.compile(r"\bthoroughly\s+and\s+accurately\b", re.IGNORECASE), "accurately"),
    (re.compile(r"[ \t]{2,}"), " "),
    (re.compile(r"\n{3,}"), "\n\n"),
)

_CONSTRAINT_TOKENS_RE = re.compile(
    r"\b(?:must(?:\s+not)?|never|only|strict|json|required|do\s+not|forbidden|prohibited|always)\b",
    re.IGNORECASE,
)
_SLOT_RE = re.compile(r"\{[a-zA-Z_][a-zA-Z0-9_\.]*\}")


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, len(text) // 4)


def _preserves_invariants(raw_text: str, cand_text: str, required_fields: Optional[List[str]] = None) -> bool:
    if not set(_SLOT_RE.findall(raw_text)).issubset(set(_SLOT_RE.findall(cand_text))):
        return False
    raw_cons = {m.lower() for m in _CONSTRAINT_TOKENS_RE.findall(raw_text)}
    cand_cons = {m.lower() for m in _CONSTRAINT_TOKENS_RE.findall(cand_text)}
    if not raw_cons.issubset(cand_cons):
        return False
    return not any(f not in cand_text for f in set(required_fields or []) if f in raw_text)


def compress_prompt_preserving_invariants(text: str, required_fields: Optional[List[str]] = None) -> str:
    """Apply lossless/structural prompt compression while keeping code fences, indentation, slots & constraints."""
    if not text or not text.strip():
        return text

    # Apply filler reduction & verbatim dedup ONLY to non-fenced, non-indented prose lines
    seen_lines: set[str] = set()
    clean_lines: List[str] = []
    in_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            clean_lines.append(line.rstrip())
            continue
        if in_fence:
            clean_lines.append(line.rstrip())
            continue
        if not stripped:
            if clean_lines and clean_lines[-1] == "":
                continue
            clean_lines.append("")
            continue
        is_indented_or_delim = line[:1] in (" ", "\t") or stripped in ("{", "}", "[", "]", "---", '"""', "'''")
        if is_indented_or_delim:
            clean_lines.append(line.rstrip())
            continue
        prose = stripped
        for pat, repl in _FILLER_PHRASES[:-1]:
            prose = pat.sub(repl, prose)
        prose = prose.strip()
        if not prose:
            continue
        if len(prose) < 12:
            clean_lines.append(prose)
        elif prose not in seen_lines:
            seen_lines.add(prose)
            clean_lines.append(prose)
    compressed = "\n".join(clean_lines).strip()

    # Invariant safety check: revert if any dynamic slot, constraint keyword, or field was dropped
    return compressed if _preserves_invariants(text, compressed, required_fields) else text


def analyze_prompt_optimization(
    graph: WorkflowGraph,
    stats: WorkflowStats,
    traces: Optional[List[ExecutionTrace]] = None,
    *,
    reflect_fn: Optional[Callable[..., str]] = None,
    eval_fn: Optional[Callable[[str, str, Dict[str, Any]], float]] = None,
    max_generations: int = 3,
) -> List[OptimizationCandidate]:
    """Compress verbose prompts structurally and evolve via Trace-Guided GEPA Pareto optimization."""
    candidates: List[OptimizationCandidate] = []
    tr_list = list(traces or [])

    for node in graph.nodes:
        raw_prompt = (node.prompt.system_prompt or "").strip()
        if not raw_prompt:
            continue
        orig_tokens = count_tokens(raw_prompt)
        if orig_tokens < 24:
            continue

        req_fields = list(node.output_fields) + list(node.prompt.output_schema_fields)
        opt_prompt, gepa_meta = run_gepa_evolution(
            node.node_id,
            raw_prompt,
            req_fields,
            tr_list,
            compress_fn=compress_prompt_preserving_invariants,
            invariant_fn=_preserves_invariants,
            token_fn=count_tokens,
            reflect_fn=reflect_fn,
            eval_fn=eval_fn,
            max_generations=max_generations,
        )

        new_tokens = count_tokens(opt_prompt)
        saved_tokens = orig_tokens - new_tokens
        quality_gain = float(gepa_meta.get("eval_score_delta") or 0.0)
        if (saved_tokens < 4 and quality_gain < 0.08) or opt_prompt == raw_prompt:
            continue

        ns = stats.node_stats.get(node.node_id)
        mean_pt = ns.mean_prompt_tokens if ns and ns.mean_prompt_tokens > 0 else float(orig_tokens)
        mean_ct = ns.mean_completion_tokens if ns and ns.mean_completion_tokens > 0 else 100.0
        base_tot = max(1.0, mean_pt + mean_ct)

        cur_model = node.model.model_id or "openai/gpt-oss-120b"
        base_1k = estimate_cost_usd(cur_model, int(mean_pt), int(mean_ct)) * 1000.0
        new_1k = estimate_cost_usd(cur_model, int(max(1.0, mean_pt - saved_tokens)), int(mean_ct)) * 1000.0
        sav_1k = round(max(0.0, base_1k - new_1k), 6)

        tok_pct = round((saved_tokens / base_tot) * 100.0, 2)
        cost_pct = round(((base_1k - new_1k) / base_1k) * 100.0, 2) if base_1k > 0 else tok_pct

        candidates.append(
            OptimizationCandidate(
                candidate_id=f"prompt_opt_{node.node_id}",
                dimension="prompt_optimization",
                title=f"Compress verbose prompt on '{node.node_id}' (-{saved_tokens} tokens/call)",
                description=(
                    f"Structural + GEPA-Lite compression reduced system prompt from {orig_tokens} to {new_tokens} tokens "
                    f"while preserving all dynamic slots and schema constraints."
                ),
                target_nodes=[node.node_id],
                estimated_latency_reduction_pct=round(min(20.0, tok_pct * 0.4), 2),
                estimated_token_reduction_pct=tok_pct,
                estimated_cost_reduction_pct=cost_pct,
                estimated_savings_usd_per_1k_runs=sav_1k,
                confidence=0.86,
                risk_level="low",
                requires_shadow_validation=True,
                codemod_specs=[
                    {
                        "type": "prompt_rewrite",
                        "node_id": node.node_id,
                        "source_file": node.source_file,
                        "original_prompt": raw_prompt,
                        "optimized_prompt": opt_prompt,
                    }
                ],
                evidence={
                    "original_tokens": orig_tokens,
                    "optimized_tokens": new_tokens,
                    "tokens_saved_per_call": saved_tokens,
                    "optimized_prompt_preview": opt_prompt[:180],
                    "gepa": gepa_meta,
                },
            )
        )

    return candidates


def build_openrouter_reflect_fn(
    provider: BaseLLMProvider,
    *,
    model: Optional[str] = None,
    skip_if_stage1_ratio: float = 0.30,
) -> Callable[..., str]:
    """
    2-Stage Trace-Guided GEPA reflector: skips LLM call completely when Stage-1 deterministic
    compression already saved `>= skip_if_stage1_ratio` and zero failure signals exist.
    """

    def _reflect(
        node_id: str,
        precompressed_prompt: str,
        feedback_signals: Optional[Dict[str, Any]] = None,
    ) -> str:
        tok_est = count_tokens(precompressed_prompt)
        if tok_est < 60:
            return precompressed_prompt

        async def _call() -> str:
            payload: Dict[str, Any] = {"node_id": node_id, "prompt": precompressed_prompt}
            if feedback_signals and feedback_signals.get("feedback_card"):
                payload["trace_feedback"] = feedback_signals["feedback_card"]
            req = LLMRequest(
                messages=[
                    {
                        "role": "system",
                        "content": "Tighten the pre-compressed prompt without dropping ANY placeholder `{...}` or rule. Address trace failure patterns concisely. Return JSON: {\"prompt\": str}.",
                    },
                    {"role": "user", "content": minified_json(payload)},
                ],
                model=model,
                temperature=0.0,
                max_tokens=1024,
                response_format={"type": "json_object"},
            )
            resp = await provider.complete(req)
            parsed: Any = json.loads(resp.content.strip())
            return str(parsed.get("prompt") or precompressed_prompt)

        try:
            return str(run_coro_safely(_call()))
        except Exception:
            return precompressed_prompt

    setattr(_reflect, "_skip_if_stage1_ratio", float(skip_if_stage1_ratio))
    return _reflect
