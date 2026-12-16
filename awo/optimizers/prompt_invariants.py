"""
Engine 4 Semantic Invariants, Polarity Equivalence, Anti-Overfit & Section Lexer (`<= 255L`).
Replaces fragile exact-word regex locks and JSON-only checks with polyglot slot/XML locks,
semantic polarity equivalence, legacy numeric/enum/forbidden-capability guards, and GEPA
trace-entity anti-overfitting verification.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from awo.ingestion.prompt_polyglot import extract_structural_tokens

FORBIDDEN_NEW_CAPABILITY_PHRASES: Tuple[str, ...] = (
    "execute shell command",
    "run shell command",
    "browse the internet",
    "search the web",
    "skip validation",
    "bypass validation",
    "bypass compliance",
    "auto-approve without",
    "ignore safety",
)

_POLARITY_GROUPS: Dict[str, re.Pattern[str]] = {
    "PROHIBIT": re.compile(
        r"\b(?:never|must\s+not|do\s+not|don['’]?t|forbidden|prohibited|disallow(?:ed)?|cannot|can['’]?t)\b",
        re.IGNORECASE,
    ),
    "REQUIRE": re.compile(
        r"\b(?:must(?!\s+not)|always|strictly|required|mandatory|only)\b",
        re.IGNORECASE,
    ),
    "FORMAT_JSON": re.compile(r"\bjson\b", re.IGNORECASE),
}

_LIST_PREFIX_RE = re.compile(
    r"^\s*(?:[-*]\s*)?(?:\[?(?:checklist|step|rule|item)\s+)?\d+[.):\]]\s*",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"\b\d+(?:\.\d+)?%?\b")
_QUOTED_ENUM_RE = re.compile(r"(?:['\"])([A-Za-z0-9_\- ]{2,40})(?:['\"])")
_ENTITY_UUID_RE = re.compile(r"\b[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b", re.IGNORECASE)
_ENTITY_CODE_RE = re.compile(r"\b(?:INV|ORD|TXN|REQ|PO|USR|ACC|CASE|TICKET)[-_#]?\d{2,}\b")
_ENTITY_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_ENTITY_LONG_ID_RE = re.compile(r"\b\d{5,}\b")
_FENCE_RE = re.compile(r"```[\s\S]*?```|~~~[\s\S]*?~~~")
_DEMO_HEAD_RE = re.compile(r"^\s*(?:#{1,4}\s*)?(?:example\s*\d*|input|output|few[-\s]?shot)\s*[:\-]", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,4}\s+.+|<[A-Za-z_][A-Za-z0-9_-]*>)\s*$")


@dataclass
class PromptSection:
    section_id: str
    kind: str  # "code_fence" | "template_control" | "demonstration" | "prose"
    heading: str
    text: str
    tokens_est: int


def tokenize_prompt_structure(text: str) -> List[PromptSection]:
    """Decompose prompt into ordered typed sections while keeping fences & template blocks verbatim."""
    if not text or not text.strip():
        return []
    sections: List[PromptSection] = []
    lines = text.splitlines()
    buf: List[str] = []
    cur_kind = "prose"
    cur_heading = ""
    in_fence = False
    fence_char = "```"

    def _flush() -> None:
        nonlocal buf
        joined = "\n".join(buf)
        if joined.strip():
            sections.append(
                PromptSection(
                    section_id=f"sec_{len(sections):02d}",
                    kind=cur_kind,
                    heading=cur_heading,
                    text=joined,
                    tokens_est=max(1, len(joined) // 4),
                )
            )
        buf = []

    for ln in lines:
        st = ln.strip()
        if not in_fence and (st.startswith("```") or st.startswith("~~~")):
            _flush()
            in_fence = True
            fence_char = st[:3]
            cur_kind, cur_heading = "code_fence", st
            buf.append(ln)
            continue
        if in_fence:
            buf.append(ln)
            if st.startswith(fence_char):
                _flush()
                in_fence = False
                cur_kind, cur_heading = "prose", ""
            continue
        if st.startswith("{%") and st.endswith("%}"):
            _flush()
            sections.append(
                PromptSection(
                    section_id=f"sec_{len(sections):02d}",
                    kind="template_control",
                    heading=st[:40],
                    text=ln,
                    tokens_est=max(1, len(ln) // 4),
                )
            )
            cur_kind, cur_heading = "prose", ""
            continue
        if _HEADING_RE.match(st):
            _flush()
            cur_kind = "demonstration" if _DEMO_HEAD_RE.match(st) else "prose"
            cur_heading = st[:80]
            buf.append(ln)
            continue
        if _DEMO_HEAD_RE.match(st) and buf and cur_kind != "demonstration":
            _flush()
            cur_kind, cur_heading = "demonstration", st[:80]
            buf.append(ln)
            continue
        if not st and buf and cur_kind == "prose" and sum(len(x) for x in buf) > 600:
            _flush()
            cur_heading = ""
            continue
        buf.append(ln)
    _flush()
    return sections


def extract_semantic_polarities(text: str) -> Set[str]:
    cleaned = _FENCE_RE.sub(" ", text or "")
    return {name for name, pat in _POLARITY_GROUPS.items() if pat.search(cleaned)}


def extract_numeric_thresholds(text: str) -> Set[str]:
    """Extract load-bearing numbers/percentages outside code fences, ignoring list numbering."""
    stripped_body = _FENCE_RE.sub(" ", text or "")
    nums: Set[str] = set()
    for ln in stripped_body.splitlines():
        body = _LIST_PREFIX_RE.sub("", ln)
        for m in _NUMBER_RE.findall(body):
            nums.add(m)
    return nums


def extract_quoted_enums(text: str) -> Set[str]:
    cleaned = _FENCE_RE.sub(" ", text or "")
    return {m.strip().lower() for m in _QUOTED_ENUM_RE.findall(cleaned) if len(m.strip()) >= 2}


def check_forbidden_capabilities(raw_text: str, cand_text: str) -> bool:
    raw_low = (raw_text or "").lower()
    cand_low = (cand_text or "").lower()
    for phrase in FORBIDDEN_NEW_CAPABILITY_PHRASES:
        if phrase in cand_low and phrase not in raw_low:
            return False
    return True


def extract_trace_sample_entities(texts: Sequence[str]) -> List[str]:
    found: List[str] = []
    seen: Set[str] = set()
    for t in texts:
        s = str(t or "")
        for pat in (_ENTITY_UUID_RE, _ENTITY_CODE_RE, _ENTITY_DATE_RE, _ENTITY_LONG_ID_RE):
            for tok in pat.findall(s):
                if tok not in seen:
                    seen.add(tok)
                    found.append(tok)
    return found[:30]


def check_anti_overfit_entities(raw_text: str, cand_text: str, sample_entities: Sequence[str]) -> bool:
    """Reject candidates leaking trace-specific IDs/dates/UUIDs not present in `raw_text` (GEPA guard)."""
    if not sample_entities:
        return True
    raw_low = (raw_text or "").lower()
    cand_low = (cand_text or "").lower()
    for ent in sample_entities:
        el = str(ent).strip().lower()
        if len(el) >= 5 and el in cand_low and el not in raw_low:
            return False
    return True


def preserves_semantic_invariants(
    raw_text: str,
    cand_text: str,
    required_fields: Optional[List[str]] = None,
) -> bool:
    """Non-destructive check: polyglot slots, control/XML tags, semantic polarities, numbers, enums & schema."""
    if not cand_text or not cand_text.strip():
        return False
    if not check_forbidden_capabilities(raw_text, cand_text):
        return False

    r_slots, r_ctrls, r_xml = extract_structural_tokens(raw_text)
    c_slots, c_ctrls, c_xml = extract_structural_tokens(cand_text)
    if not set(r_slots).issubset(set(c_slots)):
        return False
    if not set(r_ctrls).issubset(set(c_ctrls)):
        return False
    if not set(r_xml).issubset(set(c_xml)):
        return False

    raw_pol = extract_semantic_polarities(raw_text)
    cand_pol = extract_semantic_polarities(cand_text)
    if not raw_pol.issubset(cand_pol):
        return False

    if not extract_numeric_thresholds(raw_text).issubset(extract_numeric_thresholds(cand_text)):
        return False
    if not extract_quoted_enums(raw_text).issubset(extract_quoted_enums(cand_text)):
        return False

    for f in set(required_fields or []):
        if f and f in raw_text and f not in cand_text:
            return False
    return True


def dedupe_ngrams_and_demos(text: str) -> Tuple[str, int]:
    """Eliminate duplicated 6-word clauses and duplicate few-shot demo blocks while keeping fences exact."""
    sections = tokenize_prompt_structure(text)
    if not sections:
        return text, 0
    seen_demos: Set[str] = set()
    seen_clauses: Set[str] = set()
    kept_secs: List[str] = []
    defects_removed = 0

    for sec in sections:
        if sec.kind in ("code_fence", "template_control"):
            kept_secs.append(sec.text)
            continue
        if sec.kind == "demonstration":
            sig = hashlib.sha1(re.sub(r"\s+", " ", sec.text.lower()).strip().encode("utf-8")).hexdigest()[:16]
            if sig in seen_demos:
                defects_removed += 1
                continue
            seen_demos.add(sig)
            kept_secs.append(sec.text)
            continue
        kept_lines: List[str] = []
        for ln in sec.text.splitlines():
            words = [w.strip(".,;:!?\"'()[]{}").lower() for w in ln.split() if w.strip(".,;:!?\"'()[]{}")]
            if len(words) >= 6:
                ng = " ".join(words[:6])
                full_norm = " ".join(words)
                if full_norm in seen_clauses or (len(words) <= 10 and ng in seen_clauses):
                    defects_removed += 1
                    continue
                seen_clauses.add(full_norm)
                if len(words) <= 10:
                    seen_clauses.add(ng)
            kept_lines.append(ln)
        if any(x.strip() for x in kept_lines):
            kept_secs.append("\n".join(kept_lines))

    if defects_removed == 0:
        return text, 0
    return "\n\n".join(kept_secs).strip() if kept_secs else text, defects_removed


_FILLER_PHRASES: Tuple[Tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:please\s+)?ensure\s+that\s+you\s+carefully\s+", re.IGNORECASE), ""),
    (re.compile(r"\bplease\s+note\s+that\s+", re.IGNORECASE), ""),
    (re.compile(r"\byou\s+are\s+an?\s+expert\s+AI\s+assistant\s+(?:designed|tasked)\s+to\s+", re.IGNORECASE), "Role: "),
    (re.compile(r"\bin\s+order\s+to\b", re.IGNORECASE), "to"),
    (re.compile(r"\bmake\s+sure\s+(?:that\s+)?(?:you\s+)?", re.IGNORECASE), ""),
    (re.compile(r"\bit\s+is\s+(?:very\s+)?important\s+to\s+", re.IGNORECASE), ""),
    (re.compile(r"\bkindly\s+", re.IGNORECASE), ""),
    (re.compile(r"\bthoroughly\s+and\s+accurately\b", re.IGNORECASE), "accurately"),
    (re.compile(r"[ \t]{2,}"), " "),
)
_BULLET_RE = re.compile(r"^([-*+]\s+|\d+\.\s+)(.*)$")
_JSON_KV_LINE_RE = re.compile(r'^\s*"[^"]+"\s*:')
_LIST_MARK_RE = re.compile(r"^\s*[{}\[\]]")


def compress_prompt_lines(text: str, required_fields: Optional[List[str]] = None) -> str:
    """Lossless/structural compression across indented & top-level prose while locking code & slots."""
    if not text or not text.strip():
        return text
    deduped, _ = dedupe_ngrams_and_demos(text)
    seen_lines: Set[str] = set()
    clean_lines: List[str] = []
    in_fence, json_depth = False, 0

    for line in deduped.splitlines():
        st = line.strip()
        if st.startswith(("```", "~~~")):
            in_fence = not in_fence
            clean_lines.append(line.rstrip())
            continue
        if in_fence or st.startswith(("{%", "{#")) or _JSON_KV_LINE_RE.match(line):
            clean_lines.append(line.rstrip())
            continue
        if not st:
            if not (clean_lines and clean_lines[-1] == ""):
                clean_lines.append("")
            continue
        if st in ("{", "}", "[", "]", "---", '"""', "'''"):
            if st in ("{", "["):
                json_depth += 1
            elif st in ("}", "]") and json_depth > 0:
                json_depth -= 1
            clean_lines.append(line.rstrip())
            continue
        if json_depth > 0 and _LIST_MARK_RE.match(st):
            clean_lines.append(line.rstrip())
            continue
        lead_ws = line[: len(line) - len(line.lstrip(" \t"))]
        bullet, body = "", st
        bm = _BULLET_RE.match(st)
        if bm:
            bullet, body = bm.group(1), bm.group(2)
        for pat, repl in _FILLER_PHRASES:
            body = pat.sub(repl, body)
        body = body.strip()
        if not body and not bullet:
            continue
        rebuilt = f"{lead_ws}{bullet}{body}".rstrip()
        dedup_k = f"{bullet}{body}".lower()
        if len(body) < 12:
            clean_lines.append(rebuilt)
        elif dedup_k not in seen_lines:
            seen_lines.add(dedup_k)
            clean_lines.append(rebuilt)

    compressed = "\n".join(clean_lines).strip()
    return compressed if preserves_semantic_invariants(text, compressed, required_fields) else text
