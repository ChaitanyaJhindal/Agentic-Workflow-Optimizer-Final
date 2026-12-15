"""
Engine 7 Helper (`<= 140L`): Data-Driven Optimal History Window (W*) Calibration
for JetBrains-style observation masking — finds the empirical knee of lookback recall >= 95%.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Set, Tuple

from awo.indexing.context_index import msg_content_text
from awo.ir.models import SpanRecord

_TOK_RE = re.compile(r"\b(?:[A-Z]{2,}-\d+|\d{4}-\d{2}-\d{2}|[a-z]+_[0-9a-zA-Z]{3,}|[A-Za-z0-9_-]{5,})\b")
_STOP_TOKS = frozenset({"true", "false", "none", "null", "status", "error", "result", "value", "message", "content"})


def _extract_toks(obj: Any) -> Set[str]:
    if obj is None:
        return set()
    raw = obj if isinstance(obj, str) else json.dumps(obj, default=str, ensure_ascii=False)
    return {m.lower() for m in _TOK_RE.findall(raw) if m.lower() not in _STOP_TOKS}


def compute_optimal_history_window(
    sess_map: Dict[str, List[Tuple[int, SpanRecord, int, float]]],
    *,
    recall_target: float = 0.95,
    default_w: int = 2,
    max_w_cap: int = 8,
) -> Dict[str, Any]:
    """
    Measure lookback lag distance `k - j` between historical assistant/tool outputs and later
    usage across multi-turn sessions, picking the smallest window `W*` achieving >= 95% recall.
    """
    lags: List[int] = []
    max_sess_len = 0
    avg_turn_toks: List[float] = []

    for items in sess_map.values():
        items_sorted = sorted(items, key=lambda x: x[0])
        if len(items_sorted) < 2:
            continue
        max_sess_len = max(max_sess_len, len(items_sorted))
        for p in range(1, len(items_sorted)):
            delta_t = items_sorted[p][2] - items_sorted[p - 1][2]
            if delta_t > 0:
                avg_turn_toks.append(float(delta_t))

        last_intro_pos: Dict[str, int] = {}
        for pos, (_ti, sp, _htok, _noise) in enumerate(items_sorted):
            if pos >= 1 and last_intro_pos:
                user_msgs = [msg_content_text(m.get("content")) for m in sp.messages if str(m.get("role") or "").lower() == "user"]
                cur_user = user_msgs[-1] if user_msgs else str(sp.input_payload or "")
                user_ids = _extract_toks(cur_user)
                refs = (_extract_toks(sp.tool_calls) | _extract_toks(sp.output_payload)) - user_ids
                for tok in refs:
                    if tok in last_intro_pos:
                        lags.append(max(1, pos - last_intro_pos[tok]))

            intro_srcs: List[Any] = []
            if sp.output_payload is not None:
                intro_srcs.append(sp.output_payload)
            else:
                asst_msgs = [msg_content_text(m.get("content")) for m in sp.messages if str(m.get("role") or "").lower() in ("assistant", "tool")]
                if asst_msgs:
                    intro_srcs.append(asst_msgs[-1])
            for src in intro_srcs:
                for tok in _extract_toks(src):
                    last_intro_pos[tok] = pos

    turn_unit = sum(avg_turn_toks) / len(avg_turn_toks) if avg_turn_toks else 280.0
    w_max = max(default_w, min(max_w_cap, max(max(lags, default=1), max(1, max_sess_len - 1))))

    curve: List[Dict[str, Any]] = []
    for w in range(1, w_max + 1):
        rec = (sum(1 for lg in lags if lg <= w) / len(lags)) if lags else 1.0
        excess_turns = max(0, max_sess_len - 1 - w)
        saved_est = int(round(excess_turns * turn_unit))
        curve.append({
            "w": w,
            "recall": round(rec, 4),
            "retained_tokens": int(round(w * turn_unit)),
            "saved_tokens_per_session": saved_est,
        })

    if not curve:
        return {
            "optimal_window_w": default_w,
            "window_recall_at_w": 1.0,
            "window_curve": [],
            "lag_observations": 0,
            "estimated_tokens_saved_per_session": 0,
        }

    if lags:
        picked = next((r for r in curve if r["recall"] >= recall_target), curve[-1])
    elif max_sess_len >= 3:
        picked = curve[0]  # zero cross-turn dependencies across >=3 turns -> tight W=1 suffices
    else:
        picked = next((r for r in curve if r["w"] == default_w), curve[0])

    return {
        "optimal_window_w": int(picked["w"]),
        "window_recall_at_w": float(picked["recall"]),
        "window_curve": curve,
        "lag_observations": len(lags),
        "estimated_tokens_saved_per_session": int(picked["saved_tokens_per_session"]),
    }
