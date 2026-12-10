"""
4-Tier Equivalence Metrics & Statistical Bootstrap Confidence Intervals:
  - Tier 1: ID-safe Canonical Structural & Decision Match (0 decision flips allowed)
  - Tier 2: Semantic Cosine Similarity (TF-IDF)
  - Tier 3: Swap-Consistent Pairwise Judge Helper (eliminating A/B position bias)
  - Statistical Rigor: Paired Bootstrap 95% CI on Cost / Latency / Token deltas.
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

_DECISION_HINTS: Tuple[str, ...] = (
    "status",
    "approved",
    "passed",
    "required",
    "risk",
    "severity",
    "priority",
    "decision",
    "tier",
    "valid",
    "eligible",
    "recommendation",
    "verdict",
    "action",
)
_NON_DECISION_NAMES: Set[str] = {
    "id",
    "timestamp",
    "created_at",
    "updated_at",
    "run_id",
    "trace_id",
    "sku",
    "email",
    "url",
    "phone",
}
_NON_DECISION_SUFFIXES: Tuple[str, ...] = (
    "_id",
    "_ids",
    "_code",
    "_key",
    "_hash",
    "_uuid",
    "_timestamp",
    "_date",
)
_ID_RE = re.compile(r"^[A-Z]{2,6}[-_]\d+[A-Z0-9_-]*$")
_UUID_RE = re.compile(r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2})?(?:Z|[+-]\d{2}:?\d{2})?)?$")


def _try_parse_json(val: Any) -> Any:
    if isinstance(val, str):
        s = val.strip()
        if s.startswith("{") or s.startswith("["):
            try:
                return json.loads(s)
            except Exception:
                return val
    return val


def _flatten_canonical(obj: Any, prefix: str = "") -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    if isinstance(obj, dict):
        for k, v in obj.items():
            nxt = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)) and v:
                out.update(_flatten_canonical(v, nxt))
            else:
                out[nxt] = v
    elif isinstance(obj, list):
        items = obj
        if len(obj) > 1:
            if all(isinstance(x, (str, int, float, bool)) for x in obj):
                items = sorted(obj, key=lambda x: (type(x).__name__, str(x)))
            elif all(isinstance(x, dict) for x in obj):
                items = sorted(obj, key=lambda x: json.dumps(x, sort_keys=True, default=str))
        for idx, it in enumerate(items):
            nxt = f"{prefix}[{idx}]"
            if isinstance(it, (dict, list)) and it:
                out.update(_flatten_canonical(it, nxt))
            else:
                out[nxt] = it
    return out


def _is_decision_leaf(path: str, val: Any, explicit_fields: Optional[Set[str]] = None) -> bool:
    leaf = path.split(".")[-1].split("[")[0].lower()
    if explicit_fields and (path.lower() in explicit_fields or leaf in explicit_fields):
        return isinstance(val, (bool, str, int, float))
    if isinstance(val, bool):
        return True
    if not isinstance(val, str):
        return False
    if leaf in _NON_DECISION_NAMES or leaf.endswith(_NON_DECISION_SUFFIXES):
        return False
    s = val.strip()
    if not s or len(s) > 32:
        return False
    if _ID_RE.match(s) or _UUID_RE.match(s) or _DATE_RE.match(s):
        return False
    if any(h in leaf for h in _DECISION_HINTS):
        return True
    return " " not in s and ("_" in s or s.isupper())


def compute_tier1_equivalence(
    baseline_output: Any,
    optimized_output: Any,
    *,
    numeric_tolerance: float = 0.05,
    explicit_decision_fields: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Canonical decision & structural match invariant computation."""
    b = _try_parse_json(baseline_output)
    o = _try_parse_json(optimized_output)

    if not isinstance(b, (dict, list)) or not isinstance(o, (dict, list)):
        bs = str(b or "").strip()
        os_ = str(o or "").strip()
        exact = 1.0 if (bs and bs == os_) else 0.0
        return {"score": exact, "decision_flips": 0, "key_f1": exact}

    fb = _flatten_canonical(b)
    fo = _flatten_canonical(o)
    kb, ko = set(fb), set(fo)
    shared = sorted(kb & ko)
    key_f1 = 1.0 if (not kb and not ko) else ((2.0 * len(shared)) / (len(kb) + len(ko)) if kb and ko else 0.0)

    exp_set = {str(f).strip().lower() for f in explicit_decision_fields} if explicit_decision_fields else None
    dec_tot = 0
    dec_ok = 0
    flips = 0
    num_tot = 0
    num_ok = 0

    for k in shared:
        vb, vo = fb[k], fo[k]
        if _is_decision_leaf(k, vb, exp_set) or _is_decision_leaf(k, vo, exp_set):
            dec_tot += 1
            nb = vb if isinstance(vb, bool) else str(vb).strip().lower()
            no = vo if isinstance(vo, bool) else str(vo).strip().lower()
            if (isinstance(vb, bool) == isinstance(vo, bool)) and nb == no:
                dec_ok += 1
            else:
                flips += 1
        elif (
            isinstance(vb, (int, float))
            and not isinstance(vb, bool)
            and isinstance(vo, (int, float))
            and not isinstance(vo, bool)
        ):
            num_tot += 1
            if abs(float(vb) - float(vo)) <= numeric_tolerance * max(1.0, abs(float(vb))):
                num_ok += 1

    parts = [key_f1]
    if dec_tot > 0:
        parts.append(dec_ok / dec_tot)
    if num_tot > 0:
        parts.append(num_ok / num_tot)
    score = round(sum(parts) / len(parts), 4)
    return {"score": score, "decision_flips": flips, "key_f1": round(key_f1, 4)}


def _extract_semantic_text(val: Any) -> str:
    parsed = _try_parse_json(val)
    if isinstance(parsed, (dict, list)):
        flat = _flatten_canonical(parsed)
        parts: List[str] = []
        for k in sorted(flat):
            leaf = k.split(".")[-1].split("[")[0].lower()
            v = flat[k]
            if leaf in _NON_DECISION_NAMES or leaf.endswith(_NON_DECISION_SUFFIXES):
                continue
            if isinstance(v, str):
                s = v.strip()
                if _ID_RE.match(s) or _UUID_RE.match(s) or _DATE_RE.match(s):
                    continue
            parts.append(f"{leaf}: {v}")
        return "\n".join(parts).strip()
    return str(parsed or "").strip()


def compute_tier2_cosine(baseline_output: Any, optimized_output: Any) -> float:
    b_txt = _extract_semantic_text(baseline_output)
    o_txt = _extract_semantic_text(optimized_output)
    if not b_txt and not o_txt:
        return 1.0
    if not b_txt or not o_txt:
        return 0.0
    if b_txt == o_txt:
        return 1.0
    try:
        vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
        mat = vec.fit_transform([b_txt, o_txt])
        return round(float(cosine_similarity(mat[0:1], mat[1:2])[0][0]), 4)
    except ValueError:
        return 0.0


def evaluate_swap_consistent_pair(
    baseline_output: Any,
    optimized_output: Any,
    judge_callable: Callable[[Any, Any], Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Run pairwise judge in BOTH orderings `(base, opt)` and `(opt, base)` to detect
    and eliminate LLM position bias cleanly.
    """
    fwd = judge_callable(baseline_output, optimized_output)
    rev = judge_callable(optimized_output, baseline_output)

    eq_fwd = bool(fwd.get("equivalent", False))
    eq_rev = bool(rev.get("equivalent", False))
    s_fwd = float(fwd.get("score", 1.0 if eq_fwd else 0.0))
    s_rev = float(rev.get("score", 1.0 if eq_rev else 0.0))

    w_fwd = str(fwd.get("winner") or ("tie" if eq_fwd else "A")).upper()
    w_rev = str(rev.get("winner") or ("tie" if eq_rev else "A")).upper()

    # Check if forward preference contradicts reverse preference (e.g. both say "A" is better!)
    positional_inconsistent = (eq_fwd != eq_rev) or (w_fwd in ("A", "B") and w_fwd == w_rev)
    if positional_inconsistent:
        # Bias flagged: mark conservative equivalence if both didn't consistently agree
        return {
            "score": round(min(s_fwd, s_rev, 0.5), 4),
            "equivalent": False,
            "swap_consistent": False,
        }
    return {
        "score": round((s_fwd + s_rev) / 2.0, 4),
        "equivalent": eq_fwd and eq_rev,
        "swap_consistent": True,
    }


def paired_bootstrap_ci(
    baseline_values: Sequence[float],
    optimized_values: Sequence[float],
    *,
    n_bootstrap: int = 1000,
    seed: int = 42,
) -> Tuple[float, List[float]]:
    """
    Compute mean % reduction `(base - opt) / base * 100` and paired bootstrap 95% CI `[low, high]`.
    """
    if not baseline_values or len(baseline_values) != len(optimized_values):
        return 0.0, [0.0, 0.0]

    base_arr = np.asarray(baseline_values, dtype=float)
    opt_arr = np.asarray(optimized_values, dtype=float)
    mean_b = float(np.mean(base_arr))
    if mean_b <= 0:
        return 0.0, [0.0, 0.0]

    point_pct = ((mean_b - float(np.mean(opt_arr))) / mean_b) * 100.0
    if len(base_arr) == 1:
        val = round(point_pct, 2)
        return val, [val, val]

    rng = np.random.default_rng(seed)
    n = len(base_arr)
    idx = rng.integers(0, n, size=(n_bootstrap, n))
    b_res = np.mean(base_arr[idx], axis=1)
    o_res = np.mean(opt_arr[idx], axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        pct_samples = np.where(b_res > 0, ((b_res - o_res) / b_res) * 100.0, 0.0)
    low, high = np.percentile(pct_samples, [2.5, 97.5])
    return round(point_pct, 2), [round(float(low), 2), round(float(high), 2)]
