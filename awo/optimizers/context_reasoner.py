"""
Engine 7 Layer B Selective Hybrid Reasoning (`GeminiProvider` / `OpenRouterProvider` / TypeSafe JEV):
Operates EXCLUSIVELY on compact `budget_packer`-compressed evidence cards (<= 2,400 chars/card,
max 12 cards/audit, temperature=0.0, strict Pydantic JSON, ZERO raw trace dumps), with
100% deterministic offline fallback when `use_llm_reasoning=False` or no provider is available.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from awo.config import run_coro_safely
from awo.indexing.budget_packer import clip_on_line_boundary, minified_json
from awo.ir.context_models import (
    CodeGuardRecord,
    DeadContextFinding,
    PromptRuleRecord,
    RemediationPrescription,
    SemanticDeadContextVerdict,
    SemanticRuleVerdict,
)
from awo.ir.models import WorkflowGraph
from awo.providers.base import BaseLLMProvider, LLMRequest

MAX_CARD_CHARS = 2400
MAX_CARDS_PER_AUDIT = 12


def _pack_evidence_card(payload: Dict[str, Any]) -> str:
    raw = minified_json(payload)
    if len(raw) <= MAX_CARD_CHARS:
        return raw
    return clip_on_line_boundary(raw, MAX_CARD_CHARS)


def _best_guard_overlap(rule: PromptRuleRecord, guards: List[CodeGuardRecord]) -> Tuple[Optional[CodeGuardRecord], int]:
    r_terms = set(rule.referenced_terms)
    best_g: Optional[CodeGuardRecord] = None
    best_hits = 0
    for g in guards:
        g_terms = {f.lower() for f in g.enforced_fields} | {lit.lower() for lit in g.enforced_literals}
        if g.guard_kind == "json_schema_response_format" and "json" in r_terms:
            hits = 2
        else:
            hits = len(r_terms & g_terms)
        if g.guard_kind == "try_except_sanitizer" and any(w in r_terms for w in ("json", "markdown", "backticks", "parse", "valid")):
            hits = max(hits, 2)
        if hits > best_hits:
            best_hits = hits
            best_g = g
    return best_g, best_hits


def _invoke_hybrid_json(
    provider: Optional[BaseLLMProvider],
    card_dict: Dict[str, Any],
    sys_instruction: str,
    *,
    jev_question: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Call OpenRouter JEV fast-pass (when configured) or active Gemini/OpenRouter completion."""
    if provider is None:
        return None, "deterministic_fallback"
    card_str = _pack_evidence_card(card_dict)

    if jev_question and hasattr(provider, "call_jev"):
        try:
            jev_res = run_coro_safely(provider.call_jev({"evidence_card": json.loads(card_str)}, jev_question))
            ans = next(iter((jev_res.get("answers") or {}).values()), {})
            prob = float((ans.get("probabilities") or {}).get("true", ans.get("confidence", 0.5)))
            if prob >= 0.85 or prob <= 0.15:
                return {"jev_positive": prob >= 0.85, "confidence": prob, "jev": True}, f"{provider.provider_name}:jev"
        except Exception:
            pass

    async def _call() -> str:
        req = LLMRequest(
            messages=[{"role": "system", "content": sys_instruction}, {"role": "user", "content": card_str}],
            model=getattr(getattr(provider, "settings", None), "openrouter_reasoning_model", None),
            temperature=0.0,
            max_tokens=320,
            response_format={"type": "json_object"},
        )
        resp = await provider.complete(req)
        return resp.content

    try:
        parsed = json.loads(run_coro_safely(_call()).strip())
        if isinstance(parsed, dict):
            return parsed, getattr(provider, "provider_name", "llm_provider")
    except Exception:
        pass
    return None, "deterministic_fallback"


def deduplicate_code_vs_prompt_rules(
    guards: List[CodeGuardRecord],
    rules: List[PromptRuleRecord],
    *,
    provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
    card_budget: int = 4,
) -> Tuple[List[SemanticRuleVerdict], int]:
    """Judge imperative prompt rules against AST code guards on compact cards."""
    verdicts: List[SemanticRuleVerdict] = []
    cards_used = 0
    if not rules or not guards:
        return verdicts, cards_used

    for rule in rules:
        node_guards = [g for g in guards if g.node_id == rule.node_id] or guards
        matched_g, hits = _best_guard_overlap(rule, node_guards)
        if matched_g is None or hits == 0:
            continue

        llm_res: Optional[Dict[str, Any]] = None
        judged_by = "deterministic_fallback"
        if use_llm_reasoning and provider is not None and cards_used < card_budget:
            cards_used += 1
            card = {
                "rule_id": rule.rule_id,
                "node_id": rule.node_id,
                "prompt_rule": rule.sentence[:450],
                "code_guards": [{"kind": g.guard_kind, "fields": g.enforced_fields[:12], "literals": g.enforced_literals[:10], "summary": g.summary[:200]} for g in node_guards[:3]],
            }
            llm_res, judged_by = _invoke_hybrid_json(
                provider,
                card,
                'Compare prompt rule vs runtime code guards. Return JSON: {"verdict":"REDUNDANT_WITH_CODE"|"PARTIALLY_COVERED"|"MUST_KEEP_IN_PROMPT","compressed_replacement":str,"confidence":float,"rationale":str}.',
                jev_question={"is_redundant": {"type": "noul", "instructions": "Return true if the code guards already strictly enforce this prompt rule."}},
            )

        if llm_res and llm_res.get("jev"):
            verdict_str = "REDUNDANT_WITH_CODE" if llm_res["jev_positive"] else "MUST_KEEP_IN_PROMPT"
            saved = max(0, rule.tokens - 4) if verdict_str == "REDUNDANT_WITH_CODE" else 0
            verdicts.append(
                SemanticRuleVerdict(
                    rule_id=rule.rule_id, node_id=rule.node_id, verdict=verdict_str,  # type: ignore[arg-type]
                    matched_guard=matched_g.summary, compressed_replacement="", estimated_tokens_saved=saved,
                    confidence=round(float(llm_res.get("confidence", 0.85)), 3),
                    rationale="Verified via TypeSafe JEV fast-pass against AST code guards.", judged_by=judged_by,
                )
            )
        elif llm_res and str(llm_res.get("verdict")) in ("REDUNDANT_WITH_CODE", "PARTIALLY_COVERED", "MUST_KEEP_IN_PROMPT"):
            v_str = str(llm_res["verdict"])
            repl = str(llm_res.get("compressed_replacement") or "")
            saved = max(0, rule.tokens - max(0, len(repl) // 4)) if v_str != "MUST_KEEP_IN_PROMPT" else 0
            verdicts.append(
                SemanticRuleVerdict(
                    rule_id=rule.rule_id, node_id=rule.node_id, verdict=v_str,  # type: ignore[arg-type]
                    matched_guard=matched_g.summary, compressed_replacement=repl, estimated_tokens_saved=saved,
                    confidence=round(float(llm_res.get("confidence", 0.88)), 3),
                    rationale=str(llm_res.get("rationale") or matched_g.summary), judged_by=judged_by,
                )
            )
        else:
            v_str = "REDUNDANT_WITH_CODE" if hits >= 2 else "PARTIALLY_COVERED"
            saved = rule.tokens if v_str == "REDUNDANT_WITH_CODE" else max(2, rule.tokens // 2)
            verdicts.append(
                SemanticRuleVerdict(
                    rule_id=rule.rule_id, node_id=rule.node_id, verdict=v_str,  # type: ignore[arg-type]
                    matched_guard=matched_g.summary, compressed_replacement="" if v_str == "REDUNDANT_WITH_CODE" else f"Enforced by {matched_g.guard_kind}.",
                    estimated_tokens_saved=saved, confidence=0.80 if v_str == "REDUNDANT_WITH_CODE" else 0.72,
                    rationale=f"Deterministic overlap ({hits} terms) with runtime guard {matched_g.summary}.",
                    judged_by="deterministic_fallback",
                )
            )
    return verdicts, cards_used


def verify_dead_context_blocks(
    findings: List[DeadContextFinding],
    graph: WorkflowGraph,
    *,
    provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
    card_budget: int = 5,
) -> Tuple[List[SemanticDeadContextVerdict], int]:
    """Judge whether deterministic low-overlap blocks have implicit semantic necessity."""
    verdicts: List[SemanticDeadContextVerdict] = []
    cards_used = 0
    nmap = graph.node_map()

    for f in findings:
        llm_res: Optional[Dict[str, Any]] = None
        judged_by = "deterministic_fallback"
        node = nmap.get(f.node_id)

        if use_llm_reasoning and provider is not None and cards_used < card_budget:
            cards_used += 1
            card = {
                "block_id": f.block_id,
                "node_id": f.node_id,
                "role": (node.prompt.role or node.label) if node else f.node_id,
                "bucket": f.bucket,
                "block_label": f.block_label,
                "tokens": f.tokens,
                "utilization_ratio": f.utilization_ratio,
                "variance_sensitivity": f.output_variance_sensitivity,
                "sample_keys": f.overlapping_fields[:8],
            }
            llm_res, judged_by = _invoke_hybrid_json(
                provider,
                card,
                'Evaluate low-utilization prompt block. Return JSON: {"verdict":"SAFE_TO_STRIP"|"COMPRESS_TO_GLOSSARY"|"CAUSALLY_REQUIRED","confidence":float,"rationale":str}.',
                jev_question={"safe_to_strip": {"type": "noul", "instructions": "Return true if stripping this unused block preserves task correctness."}},
            )

        if llm_res and llm_res.get("jev"):
            v_str = "SAFE_TO_STRIP" if llm_res["jev_positive"] else "CAUSALLY_REQUIRED"
            verdicts.append(
                SemanticDeadContextVerdict(
                    block_id=f.block_id, node_id=f.node_id, verdict=v_str,  # type: ignore[arg-type]
                    estimated_tokens_saved=f.tokens if v_str == "SAFE_TO_STRIP" else 0,
                    confidence=round(float(llm_res.get("confidence", 0.85)), 3),
                    rationale="Verified via TypeSafe JEV fast-pass.", judged_by=judged_by,
                )
            )
        elif llm_res and str(llm_res.get("verdict")) in ("SAFE_TO_STRIP", "COMPRESS_TO_GLOSSARY", "CAUSALLY_REQUIRED"):
            v_str = str(llm_res["verdict"])
            saved = f.tokens if v_str == "SAFE_TO_STRIP" else (int(f.tokens * 0.7) if v_str == "COMPRESS_TO_GLOSSARY" else 0)
            verdicts.append(
                SemanticDeadContextVerdict(
                    block_id=f.block_id, node_id=f.node_id, verdict=v_str,  # type: ignore[arg-type]
                    estimated_tokens_saved=saved, confidence=round(float(llm_res.get("confidence", 0.85)), 3),
                    rationale=str(llm_res.get("rationale") or f.rationale), judged_by=judged_by,
                )
            )
        else:
            lbl_low = f.block_label.lower()
            is_policy = f.bucket == "static_instructions" or any(
                h in lbl_low for h in ("policy", "safety", "guard", "rule", "compliance", "constraint")
            )
            if is_policy:
                v_str = "CAUSALLY_REQUIRED"
                saved = 0
                conf = 0.78
            else:
                v_str = "SAFE_TO_STRIP" if f.utilization_ratio == 0.0 else "COMPRESS_TO_GLOSSARY"
                saved = f.tokens if v_str == "SAFE_TO_STRIP" else int(f.tokens * 0.7)
                conf = 0.84 if f.cache_break_even_passed else 0.76
            verdicts.append(
                SemanticDeadContextVerdict(
                    block_id=f.block_id, node_id=f.node_id, verdict=v_str,  # type: ignore[arg-type]
                    estimated_tokens_saved=saved, confidence=conf,
                    rationale=f.rationale, judged_by="deterministic_fallback",
                )
            )
    return verdicts, cards_used


def synthesize_architectural_remediations(
    prescriptions: List[RemediationPrescription],
    *,
    provider: Optional[BaseLLMProvider] = None,
    use_llm_reasoning: bool = True,
    remaining_card_budget: int = 3,
) -> Tuple[List[RemediationPrescription], int]:
    """Rank remediation prescriptions by Expected Tokens Saved x Latency Impact x Safety Confidence."""
    cards_used = 0
    if use_llm_reasoning and provider is not None and prescriptions and remaining_card_budget > 0:
        cards_used += 1
        card = {"top_findings": [p.model_dump() for p in prescriptions[:8]]}
        llm_res, _ = _invoke_hybrid_json(
            provider,
            card,
            'Refine action wording for top context bloat prescriptions without inventing savings numbers. Return JSON: {"actions":[{"prescription_id":str,"action":str}]}.',
        )
        if llm_res and isinstance(llm_res.get("actions"), list):
            by_id = {str(a.get("prescription_id")): str(a.get("action") or "") for a in llm_res["actions"] if isinstance(a, dict)}
            for p in prescriptions:
                if by_id.get(p.prescription_id):
                    p.action = by_id[p.prescription_id][:240]

    for p in prescriptions:
        p.priority_score = round(p.expected_tokens_saved * max(0.2, 1.0 + p.latency_impact_pct / 100.0) * p.safety_confidence, 2)
    prescriptions.sort(key=lambda x: x.priority_score, reverse=True)
    return prescriptions, cards_used
