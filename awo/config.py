"""
Framework-agnostic configuration for AWO.
Active default uses the 20-key Groq pool (`LLM_PROVIDER=groq`); OpenRouter (`LLM_PROVIDER=openrouter`)
is fully supported via config without requiring an active OpenRouter key during Groq-only operation.
"""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

_REPO_ROOT = Path(__file__).resolve().parent.parent
_DEFAULT_ENV_FILES: Tuple[Path, ...] = (
    _REPO_ROOT / ".env",
    _REPO_ROOT / "Target-MAS-Dataset-main" / ".env",
)

_SECRET_PATTERN = re.compile(
    r"\b(?:gsk_[A-Za-z0-9]{10,}|sk-or-v1-[A-Za-z0-9_-]{10,}|sk-[A-Za-z0-9_-]{16,}|ghp_[A-Za-z0-9]{16,}|AIza[A-Za-z0-9_-]{20,})\b"
    r"|Bearer\s+[A-Za-z0-9._-]{16,}"
)
_GROQ_INDEX_KEY_RE = re.compile(r"^GROQ_API_KEY_(\d+)$")


def mask_secret(raw: Optional[str]) -> str:
    """Return a non-reversible masked preview of a secret."""
    if not raw or not isinstance(raw, str):
        return "<unset>"
    s = raw.strip()
    if len(s) <= 8:
        return "****"
    return f"{s[:4]}...{s[-4:]}"


def scrub_secrets(text: str, extra_secrets: Sequence[str] = ()) -> str:
    """Redact API keys, Bearer tokens, and known secret values from strings."""
    if not text:
        return text
    out = _SECRET_PATTERN.sub(
        lambda m: "Bearer [REDACTED_SECRET]" if m.group(0).startswith("Bearer ") else "[REDACTED_SECRET]",
        str(text),
    )
    for sec in extra_secrets:
        if sec and len(sec) >= 8 and sec in out:
            out = out.replace(sec, "[REDACTED_SECRET]")
    return out


def _read_env_file_vars(path: Path) -> Dict[str, str]:
    """Minimal safe .env parser ignoring comments and handling quotes."""
    if not path.is_file():
        return {}
    parsed: Dict[str, str] = {}
    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        key = k.strip()
        val = v.strip().strip('"').strip("'")
        if key:
            parsed[key] = val
    return parsed


def discover_groq_key_entries(
    *,
    env_files: Sequence[Path] = _DEFAULT_ENV_FILES,
    environ: Optional[Dict[str, str]] = None,
) -> List[Tuple[str, str]]:
    """
    Discover configured Groq API keys as ordered `(env_var_name, secret_value)` pairs.
    Honors `AWO_SKIP_DOTENV=1` so offline tests never accidentally read developer `.env`.
    """
    merged: Dict[str, str] = {}
    skip_dotenv = os.environ.get("AWO_SKIP_DOTENV", "").strip() == "1"
    if not skip_dotenv:
        for env_p in reversed(list(env_files)):
            merged.update(_read_env_file_vars(Path(env_p)))
    merged.update(environ if environ is not None else os.environ)

    numbered: List[Tuple[int, str, str]] = []
    for k, v in merged.items():
        m = _GROQ_INDEX_KEY_RE.match(k)
        if m and v and not v.startswith("your_") and not v.endswith("_here"):
            numbered.append((int(m.group(1)), k, v.strip()))
    numbered.sort(key=lambda t: t[0])

    entries: List[Tuple[str, str]] = [(name, val) for _, name, val in numbered]
    primary = (merged.get("GROQ_API_KEY") or "").strip()
    if primary and not primary.startswith("your_") and all(val != primary for _, val in entries):
        entries.insert(0, ("GROQ_API_KEY", primary))
    return entries


class AWOSettings(BaseSettings):
    """Unified settings for AWO providers, storage, cache, and proxy surfaces."""

    model_config = SettingsConfigDict(
        env_prefix="",
        extra="ignore",
        arbitrary_types_allowed=True,
    )

    llm_provider: Literal["groq", "openrouter", "gemini", "auto"] = Field(default="openrouter")
    groq_base_url: str = Field(default="https://api.groq.com/openai/v1")
    default_groq_model: str = Field(default="openai/gpt-oss-120b")
    groq_fast_model: str = Field(default="openai/gpt-oss-20b")
    groq_max_retries: int = Field(default=6, ge=1, le=30)

    openrouter_api_key: Optional[SecretStr] = Field(default=None)
    openrouter_base_url: str = Field(default="https://openrouter.ai/api/v1")
    openrouter_site_url: str = Field(default="https://awo.local")
    openrouter_app_name: str = Field(default="AWO-Enterprise")
    default_openrouter_model: str = Field(default="qwen/qwen3-235b-a22b-2507")
    openrouter_fast_model: str = Field(default="openai/gpt-oss-120b")
    openrouter_reasoning_model: str = Field(default="deepseek/deepseek-v3.2")
    openrouter_autofix_model: str = Field(default="qwen/qwen3-coder-next")
    openrouter_jev_url: str = Field(default="https://openrouter.ai/api/v1/systemone")
    openrouter_jev_model: str = Field(default="typesafe/jev-1.14")
    typesafe_api_key: Optional[SecretStr] = Field(default=None)
    typesafe_base_url: str = Field(default="https://api.typesafe.ai/v1/systemone")
    typesafe_model: str = Field(default="jev-latest")
    typesafe_enabled: bool = Field(default=True)
    gemini_api_key: Optional[SecretStr] = Field(default=None)
    gemini_base_url: str = Field(default="https://generativelanguage.googleapis.com/v1beta/openai")
    default_gemini_model: str = Field(default="gemini-2.5-flash")
    gemini_fast_model: str = Field(default="gemini-2.5-flash-lite")

    storage_dir: Path = Field(default_factory=lambda: _REPO_ROOT / ".awo_data")
    sqlite_db_path: Optional[Path] = Field(default=None)

    cache_enabled: bool = Field(default=True)
    cache_ttl_seconds: int = Field(default=86400, ge=0)
    semantic_cache_threshold: float = Field(default=0.92, ge=0.0, le=1.0)
    request_timeout_seconds: float = Field(default=60.0, gt=0.0)
    awo_api_key: Optional[SecretStr] = Field(default=None)
    awo_admin_key: Optional[SecretStr] = Field(default=None)
    admin_trace_enabled: bool = Field(default=True)
    awo_public_url: str = Field(default="")
    awo_cors_origins: str = Field(default="")

    routing_objective: Literal["cost_first", "balanced_pareto", "latency_first"] = Field(default="cost_first")
    routing_top_k: int = Field(default=5, ge=2, le=10)
    routing_sample_count: int = Field(default=15, ge=1, le=50)
    routing_budget_per_node_usd: float = Field(default=0.15, ge=0.01)
    routing_hysteresis_margin: float = Field(default=0.15, ge=0.0, le=0.5)
    routing_catalog_ttl_seconds: int = Field(default=86400, ge=60)
    routing_latency_ceiling_ratio: float = Field(default=1.15, ge=1.0)
    routing_require_zdr: bool = Field(default=False)

    explicit_groq_keys: Optional[List[str]] = Field(default=None, exclude=True)

    @classmethod
    def from_env(
        cls,
        *,
        env_files: Sequence[Path] = _DEFAULT_ENV_FILES,
        **overrides: Any,
    ) -> "AWOSettings":
        """Load settings cleanly from environment and optional `.env` files."""
        skip_dotenv = os.environ.get("AWO_SKIP_DOTENV", "").strip() == "1"
        file_vars: Dict[str, str] = {}
        if not skip_dotenv:
            for env_p in reversed(list(env_files)):
                file_vars.update(_read_env_file_vars(Path(env_p)))
        merged = {**file_vars, **os.environ}

        init_kwargs: Dict[str, Any] = {}
        env_map = {
            "LLM_PROVIDER": "llm_provider",
            "GROQ_BASE_URL": "groq_base_url",
            "DEFAULT_GROQ_MODEL": "default_groq_model",
            "GROQ_FAST_MODEL": "groq_fast_model",
            "OPENROUTER_API_KEY": "openrouter_api_key",
            "OPENROUTER_BASE_URL": "openrouter_base_url",
            "OPENROUTER_SITE_URL": "openrouter_site_url",
            "OPENROUTER_APP_NAME": "openrouter_app_name",
            "DEFAULT_OPENROUTER_MODEL": "default_openrouter_model",
            "OPENROUTER_FAST_MODEL": "openrouter_fast_model",
            "OPENROUTER_REASONING_MODEL": "openrouter_reasoning_model",
            "OPENROUTER_AUTOFIX_MODEL": "openrouter_autofix_model",
            "OPENROUTER_JEV_URL": "openrouter_jev_url",
            "OPENROUTER_JEV_MODEL": "openrouter_jev_model",
            "TYPESAFE_API_KEY": "typesafe_api_key",
            "TYPESAFE_BASE_URL": "typesafe_base_url",
            "TYPESAFE_MODEL": "typesafe_model",
            "TYPESAFE_ENABLED": "typesafe_enabled",
            "GEMINI_API_KEY": "gemini_api_key",
            "GEMINI_BASE_URL": "gemini_base_url",
            "DEFAULT_GEMINI_MODEL": "default_gemini_model",
            "GEMINI_FAST_MODEL": "gemini_fast_model",
            "AWO_STORAGE_DIR": "storage_dir",
            "AWO_SQLITE_DB_PATH": "sqlite_db_path",
            "AWO_CACHE_ENABLED": "cache_enabled",
            "AWO_CACHE_TTL_SECONDS": "cache_ttl_seconds",
            "AWO_SEMANTIC_CACHE_THRESHOLD": "semantic_cache_threshold",
            "AWO_API_KEY": "awo_api_key",
            "AWO_ADMIN_KEY": "awo_admin_key",
            "AWO_ADMIN_TRACE_ENABLED": "admin_trace_enabled",
            "AWO_PUBLIC_URL": "awo_public_url",
            "AWO_CORS_ORIGINS": "awo_cors_origins",
            "AWO_ROUTING_OBJECTIVE": "routing_objective",
            "AWO_ROUTING_TOP_K": "routing_top_k",
            "AWO_ROUTING_SAMPLE_COUNT": "routing_sample_count",
            "AWO_ROUTING_BUDGET_PER_NODE_USD": "routing_budget_per_node_usd",
            "AWO_ROUTING_HYSTERESIS_MARGIN": "routing_hysteresis_margin",
            "AWO_ROUTING_CATALOG_TTL_SECONDS": "routing_catalog_ttl_seconds",
            "AWO_ROUTING_LATENCY_CEILING_RATIO": "routing_latency_ceiling_ratio",
            "AWO_ROUTING_REQUIRE_ZDR": "routing_require_zdr",
        }
        for env_key, attr in env_map.items():
            val = merged.get(env_key)
            if val is not None and str(val).strip() != "":
                init_kwargs[attr] = val
        if "gemini_api_key" not in init_kwargs and (merged.get("GOOGLE_API_KEY") or "").strip():
            init_kwargs["gemini_api_key"] = merged["GOOGLE_API_KEY"]

        init_kwargs.update(overrides)
        if "explicit_groq_keys" not in overrides:
            entries = discover_groq_key_entries(env_files=env_files, environ=merged)
            init_kwargs["explicit_groq_keys"] = [v for _, v in entries]
            init_kwargs["_groq_env_names"] = [k for k, _ in entries]
        return cls(**{k: v for k, v in init_kwargs.items() if k != "_groq_env_names"})

    def resolved_db_path(self) -> Path:
        base = self.sqlite_db_path if self.sqlite_db_path is not None else (Path(self.storage_dir) / "awo.sqlite3")
        base.parent.mkdir(parents=True, exist_ok=True)
        return base

    def groq_key_entries(self) -> List[Tuple[str, str]]:
        """Return `(label, secret)` tuples cleanly without writing secrets to logs."""
        if self.explicit_groq_keys is not None:
            return [(f"GROQ_API_KEY_{i + 1}", k) for i, k in enumerate(self.explicit_groq_keys) if k]
        return discover_groq_key_entries()

    def masked_summary(self) -> Dict[str, Any]:
        entries = self.groq_key_entries()
        or_key = self.openrouter_api_key.get_secret_value() if self.openrouter_api_key else None
        gem_key = self.gemini_api_key.get_secret_value() if self.gemini_api_key else None
        ts_key = self.typesafe_api_key.get_secret_value() if self.typesafe_api_key else None
        return {
            "llm_provider": self.llm_provider,
            "groq_key_count": len(entries),
            "groq_slots": [{"env_name": n, "masked": mask_secret(k)} for n, k in entries],
            "openrouter_configured": bool(or_key and not or_key.startswith("your_")),
            "openrouter_key_masked": mask_secret(or_key) if or_key else "<unset>",
            "gemini_configured": bool(gem_key and not gem_key.startswith("your_")),
            "gemini_key_masked": mask_secret(gem_key) if gem_key else "<unset>",
            "typesafe_configured": bool(ts_key and not ts_key.startswith("your_")),
            "typesafe_key_masked": mask_secret(ts_key) if ts_key else "<unset>",
            "storage_dir": str(self.storage_dir),
            "cache_enabled": self.cache_enabled,
            "awo_api_key_configured": bool(self.awo_api_key and self.awo_api_key.get_secret_value().strip()),
            "awo_admin_key_configured": bool(self.awo_admin_key and self.awo_admin_key.get_secret_value().strip()),
            "admin_trace_enabled": self.admin_trace_enabled,
        }


def run_coro_safely(coro: Any) -> Any:
    """Execute an async coroutine safely whether or not an event loop is already running."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()
