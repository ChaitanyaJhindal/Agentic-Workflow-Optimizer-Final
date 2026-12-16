"""
Engine 4 Multi-Objective Evaluation, Ordinal Dominance & Reproducibility Cache (`<= 230L`).
Enforces Guardrail #1 (ZERO invented composite weights; quality strictly decoupled from token
length), empirical defect coverage, and thread-safe WAL `awo_prompt_reflection_cache`.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from awo.optimizers.prompt_invariants import (
    check_anti_overfit_entities,
    check_forbidden_capabilities,
)

# Configurable minimum-improvement engineering bound (never disguised as a quality weight).
MIN_SAVED_TOKENS_BOUND = 4

_CONCISE_RE = re.compile(
    r"\b(?:concise(?:ly)?|brief(?:ly)?|succinct(?:ly)?|terse(?:ly)?|"
    r"without\s+(?:extra|extraneous|unnecessary)\s+(?:commentary|fluff|prose)|"
    r"only\s+required\s+(?:result|fields|keys|answers|output)|"
    r"target\s*<=\s*\d+\s*tokens?)\b",
    re.IGNORECASE,
)


def has_conciseness_directive(text: str) -> bool:
    """Detect semantic conciseness / bounded-decode directives beyond literal `'be concise;'`."""
    return bool(_CONCISE_RE.search(text or ""))


class PromptVariant(BaseModel):
    variant_id: str
    prompt_text: str
    tokens: int = 0
    est_output_tokens: int = 0
    projected_cost_per_1k_usd: float = 0.0
    eval_score: float = 0.0
    failure_coverage: float = 0.0
    structural_defects_eliminated: int = 0
    all_invariants_ok: bool = True
    generation: int = 0
    operator: str = "original"
    parents: List[str] = Field(default_factory=list)
    rationale: str = ""


def _defect_resolution_hits(cand_text: str, signals: Dict[str, Any], required_fields: Sequence[str]) -> Tuple[int, int]:
    """Count resolved observed runtime defect classes vs total observed defect classes (0-LLM-token check)."""
    classes: List[str] = list(signals.get("defect_classes_observed") or [])
    if not classes:
        return 1, 1
    low = cand_text.lower()
    hits = 0
    for cls_name in classes:
        if cls_name == "json":
            if "valid json" in low or "json keys:" in low or "matching required schema" in low:
                hits += 1
        elif cls_name == "tool":
            if "tool" in low and ("schema" in low or "argument" in low or "exact tool" in low):
                hits += 1
        elif cls_name == "code":
            if "syntax" in low or "imports" in low or "referenced variables" in low:
                hits += 1
        elif cls_name == "policy":
            if "strictly" in low or "verify" in low or "never" in low or "must" in low:
                hits += 1
        elif cls_name == "upstream_credit":
            notes = signals.get("upstream_credit_notes") or []
            needed = {f.lower() for n in notes for f in (n.get("shared_fields") or [])}
            if needed and any(f in low for f in needed):
                hits += 1
            elif "downstream" in low or "unambiguous" in low:
                hits += 1
        elif cls_name == "decode_verbosity":
            if has_conciseness_directive(cand_text):
                hits += 1
    return hits, len(classes)


def evaluate_variant_metrics(
    cand_text: str,
    raw_prompt: str,
    signals: Dict[str, Any],
    required_fields: Sequence[str],
    *,
    structural_defects_eliminated: int = 0,
    eval_fn: Optional[Any] = None,
    node_id: str = "",
) -> Tuple[float, float]:
    """Decoupled quality & defect coverage evaluation (token count NEVER enters `eval_score`)."""
    hits, total = _defect_resolution_hits(cand_text, signals, required_fields)
    cov = round(hits / max(1, total), 4)
    if eval_fn is not None:
        try:
            return round(float(eval_fn(node_id, cand_text, signals)), 6), cov
        except Exception:
            pass
    if total > 0 and signals.get("defect_classes_observed"):
        return cov, cov
    return 1.0, 1.0


def variant_passes_safety_gates(
    raw_prompt: str,
    cand_text: str,
    required_fields: Sequence[str],
    signals: Dict[str, Any],
    invariant_fn: Any,
) -> bool:
    req = list(required_fields) if required_fields else None
    if cand_text != raw_prompt and not invariant_fn(raw_prompt, cand_text, req):
        return False
    if not check_forbidden_capabilities(raw_prompt, cand_text):
        return False
    return check_anti_overfit_entities(raw_prompt, cand_text, signals.get("sample_entities") or [])


def pareto_frontier(pool: Sequence[PromptVariant]) -> List[PromptVariant]:
    """True 2D Pareto frontier maximizing `eval_score` and minimizing `projected_cost_per_1k_usd` / `tokens`."""
    frontier: List[PromptVariant] = []
    for a in pool:
        dom = any(
            b is not a
            and b.eval_score >= a.eval_score
            and b.projected_cost_per_1k_usd <= a.projected_cost_per_1k_usd
            and b.tokens <= a.tokens
            and (
                b.eval_score > a.eval_score
                or b.projected_cost_per_1k_usd < a.projected_cost_per_1k_usd
                or b.tokens < a.tokens
            )
            for b in pool
        )
        if not dom:
            frontier.append(a)
    frontier.sort(key=lambda v: (-round(v.eval_score, 6), v.projected_cost_per_1k_usd, v.tokens, v.variant_id))
    return frontier


def select_winning_variant(
    pool: Sequence[PromptVariant],
    base_v: PromptVariant,
    *,
    eval_fn_supplied: bool,
    signal_total: int,
    has_defects: bool,
    min_saved_tokens: int = MIN_SAVED_TOKENS_BOUND,
) -> PromptVariant:
    """Select winner cleanly via decoupled empirical Pareto (trace/eval) OR strict ordinal dominance."""
    valid = [v for v in pool if v.all_invariants_ok]
    if not valid:
        return base_v

    if not eval_fn_supplied and not has_defects and signal_total == 0:
        # Strict Ordinal Dominance (Guardrail #1: ZERO invented linear score weights)
        strictly_cleaner = [
            v for v in valid
            if v is not base_v
            and (base_v.tokens - v.tokens >= min_saved_tokens or v.projected_cost_per_1k_usd < base_v.projected_cost_per_1k_usd)
            and (v.structural_defects_eliminated >= 1 or v.projected_cost_per_1k_usd < base_v.projected_cost_per_1k_usd or (base_v.tokens - v.tokens >= min_saved_tokens))
        ]
        if not strictly_cleaner:
            return base_v
        return min(
            strictly_cleaner,
            key=lambda v: (v.projected_cost_per_1k_usd, v.tokens, -v.structural_defects_eliminated, v.variant_id),
        )

    # Trace / Empirical mode: never accept quality regression beyond 0.0 unless custom tolerance inapplicable
    non_regressing = [
        v for v in valid
        if v.eval_score >= base_v.eval_score - 1e-6
        and (
            v.eval_score > base_v.eval_score + 0.05
            or (base_v.tokens - v.tokens >= min_saved_tokens)
            or (v.projected_cost_per_1k_usd < base_v.projected_cost_per_1k_usd - 1e-7)
        )
    ]
    if not non_regressing:
        return base_v
    best_eval = max(v.eval_score for v in non_regressing)
    if best_eval > base_v.eval_score + 0.05:
        top = [v for v in non_regressing if v.eval_score >= best_eval - 1e-6]
        return min(top, key=lambda v: (v.projected_cost_per_1k_usd, v.tokens, v.variant_id))
    return min(non_regressing, key=lambda v: (-v.eval_score, v.projected_cost_per_1k_usd, v.tokens, v.variant_id))


class PromptReflectionLedger:
    """Thread-safe WAL SQLite cache for deterministic reproducible LLM reflection outputs."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_str = str(db_path)
        if self.db_str != ":memory:":
            Path(self.db_str).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._mem_conn: Optional[sqlite3.Connection] = (
            sqlite3.connect(":memory:", timeout=5.0, check_same_thread=False)
            if self.db_str == ":memory:"
            else None
        )
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        if self._mem_conn is not None:
            return self._mem_conn
        conn = sqlite3.connect(self.db_str, timeout=5.0, check_same_thread=False)
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_schema(self) -> None:
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    """CREATE TABLE IF NOT EXISTS awo_prompt_reflection_cache (
                        prompt_sha256 TEXT NOT NULL,
                        signals_sha256 TEXT NOT NULL,
                        model_id TEXT NOT NULL,
                        reflected_prompt TEXT NOT NULL,
                        rationale_json TEXT NOT NULL,
                        created_at REAL NOT NULL,
                        PRIMARY KEY (prompt_sha256, signals_sha256, model_id)
                    )"""
                )
                conn.commit()
            finally:
                if self._mem_conn is None:
                    conn.close()

    @staticmethod
    def key_hashes(prompt_text: str, signals: Optional[Dict[str, Any]], model_id: str) -> Tuple[str, str, str]:
        p_h = hashlib.sha256((prompt_text or "").encode("utf-8")).hexdigest()[:24]
        card = str((signals or {}).get("feedback_card") or "")
        s_h = hashlib.sha256(card.encode("utf-8")).hexdigest()[:24]
        return p_h, s_h, str(model_id or "default")

    def get(self, prompt_text: str, signals: Optional[Dict[str, Any]], model_id: str) -> Optional[str]:
        p_h, s_h, mid = self.key_hashes(prompt_text, signals, model_id)
        with self._lock:
            conn = self._connect()
            try:
                row = conn.execute(
                    "SELECT reflected_prompt FROM awo_prompt_reflection_cache WHERE prompt_sha256=? AND signals_sha256=? AND model_id=?",
                    (p_h, s_h, mid),
                ).fetchone()
            finally:
                if self._mem_conn is None:
                    conn.close()
        return str(row[0]) if row else None

    def put(self, prompt_text: str, signals: Optional[Dict[str, Any]], model_id: str, reflected_prompt: str, rationale: Optional[Dict[str, Any]] = None) -> None:
        p_h, s_h, mid = self.key_hashes(prompt_text, signals, model_id)
        with self._lock:
            conn = self._connect()
            try:
                conn.execute(
                    "INSERT OR REPLACE INTO awo_prompt_reflection_cache VALUES (?, ?, ?, ?, ?, ?)",
                    (p_h, s_h, mid, reflected_prompt, json.dumps(rationale or {}), time.time()),
                )
                conn.commit()
            finally:
                if self._mem_conn is None:
                    conn.close()

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None
