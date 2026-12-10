"""
Groq API Key Slot State & Go-Style Duration Header Parser.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

_DURATION_PART_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(ms|s|m|h)(?![a-zA-Z])", re.IGNORECASE)


def parse_duration_seconds(raw: Optional[str]) -> float:
    """Parse Groq Go-style duration headers ('500ms', '1.5s', '2m3s', '1h2m') into seconds."""
    if raw is None:
        return 0.0
    s = str(raw).strip()
    if not s:
        return 0.0
    try:
        return max(0.0, float(s))
    except ValueError:
        pass

    matches = _DURATION_PART_RE.findall(s)
    if not matches:
        return 0.0
    total = 0.0
    for val_str, unit in matches:
        val = float(val_str)
        u = unit.lower()
        if u == "ms":
            total += val / 1000.0
        elif u == "s":
            total += val
        elif u == "m":
            total += val * 60.0
        elif u == "h":
            total += val * 3600.0
    return max(0.0, total)


@dataclass
class GroqKeySlot:
    """Isolated runtime state for a single Groq API key without exposing raw credentials."""

    slot_id: str
    env_name: str
    masked_key: str
    _secret_key: str = field(repr=False)

    limit_requests: int = 30
    remaining_requests: int = 30
    reset_requests_at: float = 0.0

    limit_tokens: int = 12000
    remaining_tokens: int = 12000
    reset_tokens_at: float = 0.0

    in_flight: int = 0
    reserved_tokens: int = 0
    cooldown_until: float = 0.0
    tpd_exhausted_until: float = 0.0
    auth_failed: bool = False

    ewma_latency_ms: float = 250.0
    total_calls: int = 0
    total_429s: int = 0
    total_errors: int = 0

    def refresh_windows(self, now: float) -> None:
        if self.reset_requests_at > 0 and now >= self.reset_requests_at:
            self.remaining_requests = self.limit_requests
            self.reset_requests_at = 0.0
        if self.reset_tokens_at > 0 and now >= self.reset_tokens_at:
            self.remaining_tokens = self.limit_tokens
            self.reset_tokens_at = 0.0

    def is_healthy(self, now: float) -> bool:
        return (
            not self.auth_failed
            and now >= self.tpd_exhausted_until
            and now >= self.cooldown_until
        )

    def effective_tokens(self) -> int:
        return max(0, self.remaining_tokens - self.reserved_tokens)

    def effective_requests(self) -> int:
        return max(0, self.remaining_requests - self.in_flight)

    def score(self, est_tokens: int, now: float) -> float:
        """Higher score = better slot (high RPM/TPM headroom, low concurrency & latency)."""
        self.refresh_windows(now)
        req_ratio = self.effective_requests() / max(1, self.limit_requests)
        tok_ratio = self.effective_tokens() / max(1, self.limit_tokens)
        headroom = min(req_ratio, tok_ratio)
        if self.effective_tokens() < est_tokens:
            headroom -= 0.45
        if self.effective_requests() <= 0:
            headroom -= 0.65
        congestion_penalty = self.in_flight * 0.15 + min(0.35, self.ewma_latency_ms / 4000.0)
        return headroom - congestion_penalty

    def earliest_ready_at(self) -> float:
        if self.auth_failed:
            return float("inf")
        return max(self.cooldown_until, self.tpd_exhausted_until)

    def public_snapshot(self, now: float) -> Dict[str, Any]:
        self.refresh_windows(now)
        state = "healthy"
        if self.auth_failed:
            state = "auth_failed"
        elif now < self.tpd_exhausted_until:
            state = "tpd_exhausted"
        elif now < self.cooldown_until:
            state = "cooling_down"
        return {
            "slot_id": self.slot_id,
            "env_name": self.env_name,
            "masked_key": self.masked_key,
            "state": state,
            "remaining_requests": self.remaining_requests,
            "limit_requests": self.limit_requests,
            "remaining_tokens": self.remaining_tokens,
            "limit_tokens": self.limit_tokens,
            "in_flight": self.in_flight,
            "ewma_latency_ms": round(self.ewma_latency_ms, 1),
            "total_calls": self.total_calls,
            "total_429s": self.total_429s,
            "total_errors": self.total_errors,
        }
