"""
Shared Span Timestamp Normalization & Concurrency Interval Overlap Utilities.
Used across runtime trace collectors and Engine 3 overlap suppression so Proxy,
Legacy, Generic, and OTel traces share uniform nanosecond interval semantics.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence, Tuple


def parse_timestamp_ns(val: Any) -> int:
    """Convert ISO-8601 strings or epoch integers/floats (s/ms/us/ns) to integer nanoseconds."""
    if val is None or isinstance(val, bool) or val == "":
        return 0
    if isinstance(val, (int, float)):
        num = float(val)
    else:
        raw = str(val).strip()
        if not raw:
            return 0
        try:
            num = float(raw)
        except ValueError:
            iso = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            try:
                dt = datetime.fromisoformat(iso)
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                return max(0, int(dt.timestamp() * 1_000_000_000))
            except ValueError:
                return 0

    if num <= 0:
        return 0
    if num >= 1e17:
        return int(num)
    if num >= 1e14:
        return int(num * 1_000)
    if num >= 1e11:
        return int(num * 1_000_000)
    return int(num * 1_000_000_000)


def _pick_first(raw: Dict[str, Any], keys: Sequence[str]) -> Any:
    for k in keys:
        if k in raw and raw[k] not in (None, ""):
            return raw[k]
    return None


def resolve_span_interval_ns(raw: Dict[str, Any], latency_ms: float = 0.0) -> Tuple[int, int]:
    """Resolve `(start_time_ns, end_time_ns)` from heterogeneous trace records without guessing."""
    start_val = _pick_first(
        raw,
        ("start_time_ns", "startTimeUnixNano", "start_ns", "start_time", "started_at", "start_ts"),
    )
    end_val = _pick_first(
        raw,
        ("end_time_ns", "endTimeUnixNano", "end_ns", "end_time", "ended_at", "completed_at", "end_ts"),
    )
    s_ns = parse_timestamp_ns(start_val)
    e_ns = parse_timestamp_ns(end_val)

    if s_ns == 0 and e_ns == 0:
        off_s = _pick_first(raw, ("start_offset_ms", "start_ms"))
        off_e = _pick_first(raw, ("end_offset_ms", "end_ms"))
        if isinstance(off_s, (int, float)) and not isinstance(off_s, bool) and float(off_s) >= 0:
            s_ns = int((1000.0 + float(off_s)) * 1_000_000)
        if isinstance(off_e, (int, float)) and not isinstance(off_e, bool) and float(off_e) >= 0:
            e_ns = int((1000.0 + float(off_e)) * 1_000_000)

    dur_ns = int(max(0.0, float(latency_ms)) * 1_000_000)
    if s_ns > 0 and e_ns >= s_ns and e_ns > 0:
        return s_ns, e_ns
    if s_ns > 0 and dur_ns > 0:
        return s_ns, s_ns + dur_ns
    if e_ns > dur_ns and e_ns > 0 and dur_ns > 0:
        return max(1, e_ns - dur_ns), e_ns
    return 0, 0


def compute_interval_overlap_ratio(
    spans_a: Sequence[Tuple[int, int]],
    spans_b: Sequence[Tuple[int, int]],
) -> Optional[float]:
    """Compute max normalized wall-clock interval overlap in `[0.0, 1.0]` across valid spans."""
    valid_a = [(s, e) for s, e in spans_a if s > 0 and e > s]
    valid_b = [(s, e) for s, e in spans_b if s > 0 and e > s]
    if not valid_a or not valid_b:
        return None
    best = 0.0
    for s1, e1 in valid_a:
        for s2, e2 in valid_b:
            inter = max(0, min(e1, e2) - max(s1, s2))
            denom = max(1, min(e1 - s1, e2 - s2))
            best = max(best, min(1.0, inter / denom))
    return round(best, 4)
