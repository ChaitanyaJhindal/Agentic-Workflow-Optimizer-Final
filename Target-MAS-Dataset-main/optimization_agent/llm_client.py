"""
Unified OpenRouter Optimizer LLM Client with SQLite SHA-256 Cache & Model Tiering.
Strictly powers the optimizer & evaluation layers — NEVER Target-MAS dataset agents.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import httpx

from awo.config import AWOSettings, mask_secret, scrub_secrets
from awo.providers.base import estimate_cost_usd

logger = logging.getLogger("optimization_agent.llm_client")

_FAST_TASKS = frozenset({
    "validator_classification",
    "communication_data_handoff",
    "communication_optimization",
    "equivalence_judge",
    "quality_judge",
    "ragas_eval",
    "trace_analyst",
})


def _load_root_openrouter_settings() -> Tuple[str, AWOSettings]:
    cfg = AWOSettings.from_env()
    key = cfg.openrouter_api_key.get_secret_value().strip() if cfg.openrouter_api_key else ""
    if not key or key.startswith("your_"):
        env_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        key = "" if env_key.startswith("your_") else env_key
    return key, cfg


class OptimizerLLMClient:
    """
    Drop-in OpenRouter client matching GroqConsolidationClient interface (`provider_name`,
    `allocated_env_var`, `allocated_key_masked`, `call_json`), backed by SQLite SHA-256
    response caching, throughput routing, HTTP 402 fast-fail, and exact cost accounting.
    """

    provider_name: str = "openrouter"

    def __init__(
        self,
        *,
        task_type: str = "agent_consolidation",
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        settings: Optional[AWOSettings] = None,
        timeout_seconds: float = 45.0,
        chat_completion_fn: Optional[Callable[[str, str, str], str]] = None,
        cache_db_path: Optional[Path] = None,
    ):
        resolved_key, resolved_cfg = _load_root_openrouter_settings()
        self.settings = settings or resolved_cfg
        self._raw_key = (api_key if api_key is not None else resolved_key).strip()
        self.task_type = task_type
        if model:
            self.model = model
        elif task_type in _FAST_TASKS:
            self.model = self.settings.openrouter_fast_model
        else:
            self.model = self.settings.openrouter_reasoning_model
        self.timeout_seconds = timeout_seconds
        self._chat_completion_fn = chat_completion_fn
        self.allocated_env_var = "OPENROUTER_API_KEY"
        self.allocated_key_masked = (
            f"OPENROUTER_API_KEY (masked: {mask_secret(self._raw_key)})"
            if self._raw_key
            else "OPENROUTER_API_KEY (masked: [NOT_SET])"
        )
        self.usage_stats: Dict[str, Any] = {
            "calls": 0,
            "cache_hits": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "billed_cost_usd": 0.0,
        }
        self._lock = threading.Lock()
        self._client = httpx.Client(
            base_url=self.settings.openrouter_base_url.rstrip("/"),
            timeout=self.timeout_seconds,
        )
        db_target = cache_db_path or (Path(self.settings.storage_dir) / "optimizer_cache.sqlite3")
        self._cache_conn: Optional[sqlite3.Connection] = None
        if self.settings.cache_enabled:
            try:
                db_target.parent.mkdir(parents=True, exist_ok=True)
                self._cache_conn = sqlite3.connect(str(db_target), check_same_thread=False)
                self._cache_conn.execute(
                    "CREATE TABLE IF NOT EXISTS opt_llm_cache ("
                    "cache_key TEXT PRIMARY KEY, model TEXT, response_text TEXT, created_at REAL)"
                )
                self._cache_conn.commit()
            except Exception as exc:
                logger.debug(f"Optimizer SQLite cache disabled: {exc}")
                self._cache_conn = None

    def _cache_key(self, system_prompt: str, user_prompt: str) -> str:
        raw = f"{self.task_type}\n{self.model}\n{system_prompt}\n{user_prompt}"
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> Optional[str]:
        if self._cache_conn is None:
            return None
        with self._lock:
            row = self._cache_conn.execute(
                "SELECT response_text, created_at FROM opt_llm_cache WHERE cache_key=?",
                (key,),
            ).fetchone()
            if not row:
                return None
            if (time.time() - float(row[1])) > float(self.settings.cache_ttl_seconds):
                self._cache_conn.execute("DELETE FROM opt_llm_cache WHERE cache_key=?", (key,))
                self._cache_conn.commit()
                return None
            self.usage_stats["cache_hits"] += 1
            return str(row[0])

    def _cache_put(self, key: str, response_text: str) -> None:
        if self._cache_conn is None:
            return
        with self._lock:
            self._cache_conn.execute(
                "INSERT OR REPLACE INTO opt_llm_cache(cache_key, model, response_text, created_at) "
                "VALUES (?, ?, ?, ?)",
                (key, self.model, response_text, time.time()),
            )
            self._cache_conn.commit()

    def call_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.0,
        max_tokens: int = 2048,
        json_mode: bool = False,
        use_cache: bool = True,
    ) -> Tuple[Optional[str], Optional[str]]:
        """Execute cached OpenRouter completion call returning `(content, error)` cleanly."""
        if self._chat_completion_fn is not None:
            try:
                return self._chat_completion_fn(system_prompt, user_prompt, self.model), None
            except Exception as exc:
                safe_err = scrub_secrets(str(exc), (self._raw_key,) if self._raw_key else ())
                return None, f"llm_call_error:{type(exc).__name__}:{safe_err[:120]}"

        if not self._raw_key:
            return None, "missing_openrouter_api_key"

        ck = self._cache_key(system_prompt, user_prompt)
        if use_cache and temperature == 0.0:
            cached = self._cache_get(ck)
            if cached is not None:
                return cached, None

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
            "provider": {"sort": "throughput"},
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._raw_key}",
            "HTTP-Referer": self.settings.openrouter_site_url,
            "X-Title": self.settings.openrouter_app_name,
        }

        last_err = ""
        for attempt in range(3):
            try:
                resp = self._client.post("/chat/completions", json=payload, headers=headers)
            except httpx.HTTPError as exc:
                last_err = scrub_secrets(str(exc), (self._raw_key,))
                time.sleep(min(2.0, 0.3 * (2 ** attempt)))
                continue

            if resp.status_code == 200:
                data = resp.json()
                choices = data.get("choices") or []
                msg = (choices[0] or {}).get("message") or {} if choices else {}
                content = str(msg.get("content") or "")
                usage = data.get("usage") or {}
                pt = int(usage.get("prompt_tokens") or 0)
                ct = int(usage.get("completion_tokens") or 0)
                cost_raw = usage.get("cost")
                cost = float(cost_raw) if cost_raw is not None else estimate_cost_usd(self.model, pt, ct)
                with self._lock:
                    self.usage_stats["calls"] += 1
                    self.usage_stats["prompt_tokens"] += pt
                    self.usage_stats["completion_tokens"] += ct
                    self.usage_stats["billed_cost_usd"] = round(
                        self.usage_stats["billed_cost_usd"] + cost,
                        8,
                    )
                if use_cache and temperature == 0.0 and content.strip():
                    self._cache_put(ck, content)
                return content, None

            last_err = scrub_secrets(resp.text[:240], (self._raw_key,))
            if resp.status_code == 400 and json_mode and "response_format" in payload:
                payload.pop("response_format", None)
                continue
            if resp.status_code in (400, 401, 402, 403, 404, 422):
                return None, f"openrouter_http_{resp.status_code}:{last_err[:120]}"
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(min(2.0, 0.4 * (2 ** attempt)))
                continue
            return None, f"openrouter_http_{resp.status_code}:{last_err[:120]}"

        return None, f"openrouter_exhausted:{last_err[:120]}"

    def call_json(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.0,
        max_tokens: int = 4096,
    ) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Invoke OpenRouter expecting a parsed JSON dictionary."""
        raw_text, err = self.call_text(
            system_prompt,
            user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        if err is not None:
            return None, err
        from optimization_agent.consolidation.groq_client import _parse_json_response

        return _parse_json_response(raw_text or "")


def get_optimizer_llm_client(
    task_type: str,
    *,
    key_manager: Any = None,
    groq_client: Optional[Any] = None,
    model: Optional[str] = None,
) -> Any:
    """
    Return the active optimizer LLM client:
      - Preserves explicit `groq_client` injections (unit tests or explicit caller overrides)
      - Defaults to OpenRouter (`OptimizerLLMClient`) whenever `OPENROUTER_API_KEY` is configured
        and `OPTIMIZER_LLM_PROVIDER != 'groq'`
      - Falls back to `GroqConsolidationClient` otherwise.
    """
    if groq_client is not None:
        return groq_client
    pref = os.getenv("OPTIMIZER_LLM_PROVIDER", "").strip().lower()
    key, cfg = _load_root_openrouter_settings()
    if pref != "groq" and key and os.getenv("AWO_SKIP_DOTENV", "").strip() != "1":
        return OptimizerLLMClient(task_type=task_type, model=model, api_key=key, settings=cfg)
    if pref == "openrouter" and key:
        return OptimizerLLMClient(task_type=task_type, model=model, api_key=key, settings=cfg)
    from optimization_agent.consolidation.groq_client import GroqConsolidationClient

    return GroqConsolidationClient(
        key_manager=key_manager,
        model=model,
        task_type=task_type,
    )
