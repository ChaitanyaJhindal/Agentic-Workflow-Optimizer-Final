"""
OpenRouter-First TypeSafe JEV System One Client (`typesafe/jev-1.14`) with Direct TypeSafe Fallback.
Handles JEV evaluation strictly for the optimizer & verification layers.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Any, Dict, List, Optional, Tuple
import requests

from awo.config import AWOSettings, scrub_secrets

logger = logging.getLogger("optimization_agent.model_selection.jev_client")

DEFAULT_JEV_ENDPOINT = "https://api.typesafe.ai/v1/systemone"
DEFAULT_JEV_MODEL = "jev-latest"
DEFAULT_OPENROUTER_JEV_ENDPOINT = "https://openrouter.ai/api/v1/systemone"
DEFAULT_OPENROUTER_JEV_MODEL = "typesafe/jev-1.14"


def get_jev_api_key() -> str:
    """Retrieve the TypeSafe JEV API key (or OpenRouter key if OpenRouter JEV is configured)."""
    cfg = AWOSettings.from_env()
    or_key = cfg.openrouter_api_key.get_secret_value().strip() if cfg.openrouter_api_key else ""
    ts_key = os.getenv("TYPESAFE_API_KEY", "").strip()
    if or_key and not or_key.startswith("your_"):
        return or_key
    if ts_key:
        return ts_key
    raise ValueError(
        "Missing OPENROUTER_API_KEY or TYPESAFE_API_KEY environment variable."
    )


def _resolve_jev_targets(
    *,
    model: Optional[str],
    endpoint: Optional[str],
    api_key: Optional[str],
) -> List[Tuple[str, str, str, str]]:
    """Build ordered list of `(label, endpoint, model, bearer_token)` targets."""
    if api_key or endpoint:
        token = api_key or os.getenv("TYPESAFE_API_KEY", "").strip()
        if not token:
            token = get_jev_api_key()
        ep = endpoint or os.getenv("TYPESAFE_BASE_URL", DEFAULT_JEV_ENDPOINT)
        m = model or os.getenv("TYPESAFE_MODEL", DEFAULT_JEV_MODEL)
        return [("explicit", ep, m, token)]

    targets: List[Tuple[str, str, str, str]] = []
    cfg = AWOSettings.from_env()
    ts_key = (cfg.typesafe_api_key.get_secret_value().strip() if cfg.typesafe_api_key else "") or os.getenv("TYPESAFE_API_KEY", "").strip()
    if cfg.typesafe_enabled and ts_key and not ts_key.startswith("your_"):
        targets.append((
            "typesafe_direct",
            os.getenv("TYPESAFE_BASE_URL", cfg.typesafe_base_url or DEFAULT_JEV_ENDPOINT),
            model or os.getenv("TYPESAFE_MODEL", cfg.typesafe_model or DEFAULT_JEV_MODEL),
            ts_key,
        ))

    or_key = cfg.openrouter_api_key.get_secret_value().strip() if cfg.openrouter_api_key else ""
    pref = os.getenv("OPTIMIZER_LLM_PROVIDER", "").strip().lower()
    if pref != "groq" and or_key and not or_key.startswith("your_"):
        targets.append((
            "openrouter_jev",
            os.getenv("OPENROUTER_JEV_URL", cfg.openrouter_jev_url or DEFAULT_OPENROUTER_JEV_ENDPOINT),
            model or os.getenv("OPENROUTER_JEV_MODEL", cfg.openrouter_jev_model or DEFAULT_OPENROUTER_JEV_MODEL),
            or_key,
        ))
    return targets


def call_jev(
    state: Dict[str, Any],
    questions: Dict[str, Any],
    model: Optional[str] = None,
    endpoint: Optional[str] = None,
    timeout: int = 30,
    api_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Call OpenRouter-hosted TypeSafe JEV (`typesafe/jev-1.14`) first, falling back to direct TypeSafe."""
    targets = _resolve_jev_targets(model=model, endpoint=endpoint, api_key=api_key)
    if not targets:
        raise ValueError("Missing OPENROUTER_API_KEY or TYPESAFE_API_KEY for JEV call.")

    last_error = "no_jev_target_attempted"
    for label, target_ep, target_model, token in targets:
        payload = {"model": target_model, "state": state, "questions": questions}
        headers = {"Authorization": f"Bearer {token}", "Content-Type": "application/json"}
        if label == "openrouter_jev":
            headers["HTTP-Referer"] = "https://awo.local"
            headers["X-Title"] = "AWO-Enterprise"

        response = None
        for delay in (0, 1, 2):
            if delay > 0:
                time.sleep(delay)
            try:
                response = requests.post(target_ep, headers=headers, json=payload, timeout=timeout)
                if response.status_code not in (429, 529, 503):
                    break
            except requests.RequestException as exc:
                last_error = scrub_secrets(str(exc), (token,))
                response = None

        if response is not None and response.ok:
            data = response.json()
            if isinstance(data, dict) and data.get("answers"):
                return data
            last_error = f"{label}:empty_answers"
            continue

        if response is not None:
            snippet = scrub_secrets(response.text[:400], (token,))
            last_error = f"{label}:http_{response.status_code}:{snippet}"
            if response.status_code == 402 and len(targets) == 1:
                break
            logger.warning(f"JEV target '{label}' failed ({response.status_code}); trying next target if configured.")

    raise RuntimeError(f"JEV API request failed across {len(targets)} target(s): {last_error}")
