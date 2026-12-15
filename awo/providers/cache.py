"""
Two-Tier Exact + Semantic Response Cache with Prefix Cache Detection.
Backed by SQLite WAL storage for deterministic replay & live proxy cost reduction.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from awo.providers.base import LLMRequest, LLMResponse


_ENTITY_NUM_RE = re.compile(
    r"(?:[A-Z]{2,8}[-_]\d+[A-Z0-9_-]*|[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}|#\d+|\$\s*\d[\d,]*(?:\.\d+)?|\b\d{4}-\d{2}-\d{2}\b|\b\d+(?:\.\d+)?\b)"
)
_NEGATION_RE = re.compile(r"\b(?:not|no|never|except|without|reject|deny|false|exclude|prohibit)\b", re.IGNORECASE)


def canonical_prompt_text(messages: List[Dict[str, Any]]) -> str:
    """Flatten chat messages into normalized text for semantic matching."""
    parts: List[str] = []
    for m in messages:
        role = str(m.get("role") or "user")
        content = m.get("content") or ""
        parts.append(f"{role}:{content}")
    return "\n".join(parts).strip()


def dynamic_user_text(messages: List[Dict[str, Any]]) -> str:
    """Extract only dynamic non-system messages so large static prefixes never dilute cosine matching."""
    parts = [
        f"{str(m.get('role') or 'user')}:{m.get('content') or ''}"
        for m in messages
        if str(m.get("role") or "user") not in ("system", "developer")
    ]
    return "\n".join(parts).strip() or canonical_prompt_text(messages)


def _entity_signature(text: str) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    nums_ids = tuple(sorted(m.replace(" ", "").lower() for m in _ENTITY_NUM_RE.findall(text or "")))
    negs = tuple(sorted(m.lower() for m in _NEGATION_RE.findall(text or "")))
    return nums_ids, negs


def _response_format_hash(response_format: Optional[Dict[str, Any]]) -> str:
    if not response_format:
        return ""
    return hashlib.sha256(json.dumps(response_format, sort_keys=True, ensure_ascii=False, default=str).encode("utf-8")).hexdigest()[:16]


def compute_exact_key(request: LLMRequest, model_id: str) -> str:
    payload = {
        "tenant_id": request.tenant_id or "default",
        "model": model_id,
        "messages": request.messages,
        "tools": request.tools or [],
        "response_format": request.response_format or {},
        "temperature": round(float(request.temperature), 3),
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def compute_prefix_hash(messages: List[Dict[str, Any]]) -> str:
    """Hash static system/developer prefix blocks so KV-cacheable prefix reuse can be measured."""
    sys_msgs = [m for m in messages if str(m.get("role")) in ("system", "developer")]
    if not sys_msgs:
        return ""
    raw = json.dumps(sys_msgs, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class TwoTierSemanticCache:
    """
    SQLite-backed Exact SHA-256 + Semantic TF-IDF/Embedding Cosine cache.
    Thread-safe for use across proxy workers and async engines.
    """

    def __init__(
        self,
        db_path: Path,
        *,
        ttl_seconds: int = 86400,
        semantic_threshold: float = 0.92,
        max_semantic_candidates: int = 250,
        embed_fn: Optional[Callable[[List[str]], List[List[float]]]] = None,
    ):
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = max(0, int(ttl_seconds))
        self.semantic_threshold = float(semantic_threshold)
        self.max_semantic_candidates = max(10, int(max_semantic_candidates))
        self.embed_fn = embed_fn

        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._init_schema()

        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0
        self.prefix_hits = 0
        self.tokens_saved = 0
        self.cost_saved_usd = 0.0
        self._seen_prefixes: set[str] = set()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_cache (
                    exact_key TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL DEFAULT 'default',
                    model_id TEXT NOT NULL,
                    prefix_hash TEXT NOT NULL,
                    response_format_hash TEXT NOT NULL DEFAULT '',
                    prompt_text TEXT NOT NULL,
                    user_text TEXT NOT NULL DEFAULT '',
                    response_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    hit_count INTEGER NOT NULL DEFAULT 0
                )
                """
            )
            cols = {r[1] for r in self._conn.execute("PRAGMA table_info(llm_cache)").fetchall()}
            for col_name, ddl in (
                ("tenant_id", "ALTER TABLE llm_cache ADD COLUMN tenant_id TEXT NOT NULL DEFAULT 'default'"),
                ("response_format_hash", "ALTER TABLE llm_cache ADD COLUMN response_format_hash TEXT NOT NULL DEFAULT ''"),
                ("user_text", "ALTER TABLE llm_cache ADD COLUMN user_text TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in cols:
                    self._conn.execute(ddl)
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_llm_cache_model_exp ON llm_cache(model_id, tenant_id, prefix_hash, expires_at)"
            )
            self._conn.commit()

    def record_prefix_observation(self, messages: List[Dict[str, Any]]) -> bool:
        p_hash = compute_prefix_hash(messages)
        if not p_hash:
            return False
        with self._lock:
            hit = p_hash in self._seen_prefixes
            self._seen_prefixes.add(p_hash)
            if hit:
                self.prefix_hits += 1
            return hit

    def _is_cacheable(self, request: LLMRequest) -> bool:
        # Never serve stale/semantic cache for high-temperature creative runs
        return float(request.temperature) <= 0.2 and not request.tools

    def lookup(self, request: LLMRequest, model_id: str) -> Optional[LLMResponse]:
        if not self._is_cacheable(request):
            self.misses += 1
            return None

        now = time.time()
        e_key = compute_exact_key(request, model_id)
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM llm_cache WHERE exact_key = ? AND expires_at > ?",
                (e_key, now),
            ).fetchone()
            if row is not None:
                self._conn.execute(
                    "UPDATE llm_cache SET hit_count = hit_count + 1 WHERE exact_key = ?",
                    (e_key,),
                )
                self._conn.commit()
                resp = LLMResponse.model_validate_json(row[0])
                resp.cached = True
                resp.cache_tier = "exact"
                self.exact_hits += 1
                self.tokens_saved += resp.usage.total_tokens
                self.cost_saved_usd += resp.usage.estimated_cost_usd
                return resp

            tenant = request.tenant_id or "default"
            p_hash = compute_prefix_hash(request.messages)
            rf_hash = _response_format_hash(request.response_format)
            candidates = self._conn.execute(
                """
                SELECT exact_key, CASE WHEN user_text != '' THEN user_text ELSE prompt_text END AS match_text, response_json
                FROM llm_cache
                WHERE model_id = ? AND tenant_id = ? AND prefix_hash = ? AND response_format_hash = ? AND expires_at > ?
                ORDER BY created_at DESC
                LIMIT ?
                """,
                (model_id, tenant, p_hash, rf_hash, now, self.max_semantic_candidates),
            ).fetchall()

        if candidates:
            q_text = dynamic_user_text(request.messages)
            matched_row = self._best_semantic_match(q_text, candidates)
            if matched_row is not None:
                m_key, m_json = matched_row
                with self._lock:
                    self._conn.execute(
                        "UPDATE llm_cache SET hit_count = hit_count + 1 WHERE exact_key = ?",
                        (m_key,),
                    )
                    self._conn.commit()
                resp = LLMResponse.model_validate_json(m_json)
                resp.cached = True
                resp.cache_tier = "semantic"
                self.semantic_hits += 1
                self.tokens_saved += resp.usage.total_tokens
                self.cost_saved_usd += resp.usage.estimated_cost_usd
                return resp

        self.misses += 1
        return None

    def _best_semantic_match(
        self,
        query_text: str,
        candidates: List[Tuple[str, str, str]],
    ) -> Optional[Tuple[str, str]]:
        texts = [c[1] for c in candidates]
        if not query_text.strip() or not texts:
            return None
        q_sig = _entity_signature(query_text)
        filtered = [c for c in candidates if _entity_signature(c[1]) == q_sig]
        if not filtered:
            return None
        texts = [c[1] for c in filtered]
        candidates = filtered

        if self.embed_fn is not None:
            vecs = np.array(self.embed_fn([query_text] + texts), dtype=float)
            sims = cosine_similarity(vecs[0:1], vecs[1:])[0]
        else:
            try:
                vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
                mat = vec.fit_transform([query_text] + texts)
                sims = cosine_similarity(mat[0:1], mat[1:])[0]
            except ValueError:
                return None

        best_idx = int(np.argmax(sims))
        if float(sims[best_idx]) >= self.semantic_threshold:
            return candidates[best_idx][0], candidates[best_idx][2]
        return None

    def store(self, request: LLMRequest, model_id: str, response: LLMResponse) -> None:
        if not self._is_cacheable(request) or self.ttl_seconds <= 0:
            return
        now = time.time()
        tenant = request.tenant_id or "default"
        e_key = compute_exact_key(request, model_id)
        p_hash = compute_prefix_hash(request.messages)
        rf_hash = _response_format_hash(request.response_format)
        p_text = canonical_prompt_text(request.messages)
        u_text = dynamic_user_text(request.messages)
        raw_json = response.model_dump_json()

        with self._lock:
            self._conn.execute(
                """
                INSERT INTO llm_cache(exact_key, tenant_id, model_id, prefix_hash, response_format_hash, prompt_text, user_text, response_json, created_at, expires_at, hit_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(exact_key) DO UPDATE SET
                    response_json = excluded.response_json,
                    user_text = excluded.user_text,
                    created_at = excluded.created_at,
                    expires_at = excluded.expires_at
                """,
                (e_key, tenant, model_id, p_hash, rf_hash, p_text, u_text, raw_json, now, now + self.ttl_seconds),
            )
            self._conn.commit()

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            count_row = self._conn.execute("SELECT COUNT(*) FROM llm_cache").fetchone()
        total_lookups = self.exact_hits + self.semantic_hits + self.misses
        total_hits = self.exact_hits + self.semantic_hits
        return {
            "entries": int(count_row[0]) if count_row else 0,
            "exact_hits": self.exact_hits,
            "semantic_hits": self.semantic_hits,
            "misses": self.misses,
            "prefix_hits": self.prefix_hits,
            "hit_rate_pct": round((total_hits / total_lookups) * 100.0, 2) if total_lookups else 0.0,
            "tokens_saved": self.tokens_saved,
            "cost_saved_usd": round(self.cost_saved_usd, 6),
        }

    def close(self) -> None:
        with self._lock:
            self._conn.close()
