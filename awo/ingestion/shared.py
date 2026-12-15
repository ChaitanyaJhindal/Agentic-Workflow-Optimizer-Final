"""
Shared polyglot AST/TS extraction utilities for code ingestion.
"""

from __future__ import annotations

import ast
import re
from typing import Dict, List, Optional, Set, Tuple

from awo.ir.models import PromptTemplate, ToolSpec

SKIP_DIRS: Set[str] = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    "node_modules",
    ".pytest_cache",
    "dist",
    "build",
    ".awo_data",
}

IMPURE_HINTS: Tuple[str, ...] = (
    "write",
    "delete",
    "remove",
    "drop",
    "insert",
    "update",
    "execute",
    "commit",
    "send_email",
    "smtp",
    "post",
    "put",
    "patch",
    "publish",
    "charge",
    "refund",
    "mutate",
)

_EXTENDED_IMPURE_HINTS: Tuple[str, ...] = (
    "upsert",
    "save",
    "append",
    "notify",
    "webhook",
    "book",
    "transfer",
    "create",
    "deploy",
    "emit",
    "enqueue",
)

ALL_IMPURE_HINTS: Tuple[str, ...] = IMPURE_HINTS + _EXTENDED_IMPURE_HINTS

_PURE_HINTS: Tuple[str, ...] = (
    "read",
    "get",
    "fetch",
    "search",
    "lookup",
    "query",
    "find",
    "select",
    "parse",
    "extract",
    "compute",
    "validate",
    "check",
    "score",
    "summarize",
)

_VALIDATION_GATE_HINTS: Tuple[str, ...] = (
    "validat",
    "audit",
    "compliance",
    "verify",
    "verification",
    "qa_",
    "review",
    "guard",
    "approval",
    "policy",
    "safety",
)

LLM_CALL_METHODS: Tuple[str, ...] = (
    "completions.create",
    "messages.create",
    "responses.create",
    "generate_content",
    "acompletion",
    "completion",
    "run_agent_task",
    "invoke",
    "ainvoke",
    "run",
    "run_sync",
)

_HTTP_CALL_METHODS: Tuple[str, ...] = ("post", "request")
_LLM_URL_HINTS: Tuple[str, ...] = (
    "/chat/completions",
    "/messages",
    "/responses",
    "generatecontent",
    "openrouter.ai",
    "api.openai.com",
    "api.anthropic.com",
    "api.groq.com",
    "generativelanguage.googleapis.com",
)

_DYNAMIC_SLOT_RE = re.compile(r"\{([a-zA-Z_][a-zA-Z0-9_\.]*)\}|\$\{([a-zA-Z_][a-zA-Z0-9_\.]*)\}")


def _ident_tokens(name: str) -> Tuple[Set[str], str]:
    """Split camelCase/snake_case/dotted identifiers into normalized whole tokens + underscore phrase."""
    if not name:
        return set(), ""
    s = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(name))
    norm = re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")
    tokens = {tok for tok in norm.split("_") if tok}
    return tokens, norm


def _matches_hint_tokens(tokens: Set[str], norm: str, hints: Tuple[str, ...], *, head_tok: str = "") -> List[str]:
    padded = f"_{norm}_" if norm else ""
    read_heads = {"read", "get", "fetch", "lookup", "find", "select", "search", "query"}
    hits: List[str] = []
    for h in hints:
        if "_" in h:
            if f"_{h}_" in padded:
                hits.append(h)
        elif h in tokens:
            if h == "book" and head_tok in read_heads:
                continue
            hits.append(h)
    return hits


def classify_purity_tri_state(name: str) -> str:
    """Return 3-state purity: `'known_impure'`, `'verified_pure'`, or `'unknown_opaque'`."""
    tokens, norm = _ident_tokens(name)
    head = norm.split("_", 1)[0] if norm else ""
    if _matches_hint_tokens(tokens, norm, ALL_IMPURE_HINTS, head_tok=head):
        return "known_impure"
    if _matches_hint_tokens(tokens, norm, _PURE_HINTS):
        return "verified_pure"
    return "unknown_opaque"


def classify_tool_purity(name: str) -> ToolSpec:
    tokens, norm = _ident_tokens(name)
    head = norm.split("_", 1)[0] if norm else ""
    effects = _matches_hint_tokens(tokens, norm, ALL_IMPURE_HINTS, head_tok=head)
    pure_hits = _matches_hint_tokens(tokens, norm, _PURE_HINTS)
    is_pure = len(effects) == 0 or (bool(pure_hits) and not effects)
    return ToolSpec(name=name, is_pure=is_pure, side_effects=effects)


def is_validation_name(name: str, text: str = "") -> bool:
    comb = f"{name} {text}".lower()
    return any(h in comb for h in _VALIDATION_GATE_HINTS)


def build_prompt_template(
    *,
    system_prompt: str = "",
    user_prompt: str = "",
    role: Optional[str] = None,
    goal: Optional[str] = None,
    backstory: Optional[str] = None,
    output_fields: Optional[List[str]] = None,
) -> PromptTemplate:
    slots: List[str] = []
    for m in _DYNAMIC_SLOT_RE.finditer(f"{system_prompt}\n{user_prompt}"):
        s = m.group(1) or m.group(2)
        if s and s not in slots:
            slots.append(s)

    static_chars = len(system_prompt)
    for m in _DYNAMIC_SLOT_RE.finditer(system_prompt):
        static_chars = min(static_chars, m.start())
        break
    if user_prompt and static_chars == len(system_prompt):
        first_dyn = _DYNAMIC_SLOT_RE.search(user_prompt)
        static_chars += first_dyn.start() if first_dyn else len(user_prompt)

    combined_len = len(system_prompt) + len(user_prompt) + len(role or "") + len(goal or "") + len(backstory or "")
    return PromptTemplate(
        system_prompt=system_prompt,
        user_prompt_template=user_prompt,
        static_prefix_chars=static_chars,
        dynamic_slot_names=slots,
        estimated_prompt_tokens=max(0, combined_len // 4) if combined_len else 0,
        role=role,
        goal=goal,
        backstory=backstory,
        output_schema_fields=list(output_fields or []),
    )


def infer_provider(frameworks: Set[str], model_id: str, client_hint: str = "") -> str:
    low_m = (model_id or "").lower()
    low_c = (client_hint or "").lower()
    if "openrouter" in frameworks or "openrouter" in low_c:
        return "openrouter"
    if "google" in frameworks or "gemini" in low_m or "generativelanguage" in low_c:
        return "google"
    if "anthropic" in frameworks or "claude" in low_m:
        return "anthropic"
    if "groq" in frameworks or "groq" in low_c or low_m.startswith(("llama-", "qwen/", "moonshotai/")):
        return "groq"
    if "openai" in frameworks or low_m.startswith(("gpt-", "o1", "o3", "o4")):
        return "openai"
    return "openai_compatible"


def is_http_llm_call(call_node: ast.Call, cname: str) -> bool:
    """Detect raw `requests.post` / `httpx.post` calls targeting LLM endpoints or sending `messages`."""
    low_c = cname.lower()
    if not any(low_c == m or low_c.endswith(f".{m}") for m in _HTTP_CALL_METHODS):
        return False
    for arg in call_node.args[:2]:
        url = safe_str(arg)
        if url and any(h in url.lower() for h in _LLM_URL_HINTS):
            return True
    kws = {kw.arg: kw.value for kw in call_node.keywords if kw.arg}
    url_kw = safe_str(kws.get("url"))
    if url_kw and any(h in url_kw.lower() for h in _LLM_URL_HINTS):
        return True
    json_arg = kws.get("json")
    if isinstance(json_arg, ast.Dict):
        keys = {safe_str(k) for k in json_arg.keys}
        if "messages" in keys:
            return True
    return False


def extract_json_payload_fields(arg_node: Optional[ast.AST]) -> Tuple[Optional[str], str, str]:
    """Extract `(model_id, sys_prompt, user_prompt)` from `json={...}` HTTP request dict."""
    if not isinstance(arg_node, ast.Dict):
        return None, "", ""
    kv = {safe_str(k): v for k, v in zip(arg_node.keys, arg_node.values)}
    model_id = safe_str(kv.get("model"))
    sys_p, usr_p = extract_messages_prompts(kv.get("messages"))
    return model_id, sys_p, usr_p


def safe_str(node: Optional[ast.AST]) -> Optional[str]:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.JoinedStr):
        parts: List[str] = []
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                parts.append(val.value)
            elif isinstance(val, ast.FormattedValue):
                try:
                    parts.append("{" + ast.unparse(val.value) + "}")
                except Exception:
                    parts.append("{expr}")
        return "".join(parts)
    return None


def call_dotted_name(func_node: ast.AST) -> str:
    try:
        return ast.unparse(func_node)
    except Exception:
        return ""


def extract_messages_prompts(arg_node: Optional[ast.AST]) -> Tuple[str, str]:
    sys_parts: List[str] = []
    usr_parts: List[str] = []
    if not isinstance(arg_node, (ast.List, ast.Tuple)):
        return "", ""
    for elt in arg_node.elts:
        if not isinstance(elt, ast.Dict):
            continue
        kv: Dict[str, str] = {}
        for k, v in zip(elt.keys, elt.values):
            ks = safe_str(k)
            if ks is not None:
                kv[ks] = safe_str(v) or ""
        role = str(kv.get("role") or "").lower()
        content = kv.get("content") or ""
        if role in ("system", "developer"):
            sys_parts.append(content)
        elif role == "user":
            usr_parts.append(content)
    return "\n".join(sys_parts), "\n".join(usr_parts)


def extract_dict_keys_returned(fn_node: ast.AST) -> List[str]:
    fields: List[str] = []
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
            for k in sub.value.keys:
                ks = safe_str(k)
                if ks and ks not in fields:
                    fields.append(ks)
    return fields


def extract_subscript_reads(fn_node: ast.AST) -> Dict[str, List[str]]:
    reads: Dict[str, List[str]] = {}
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
            key = safe_str(sub.slice)
            if key:
                bucket = reads.setdefault(sub.value.id, [])
                if key not in bucket:
                    bucket.append(key)
        elif (
            isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "get"
            and isinstance(sub.func.value, ast.Name)
            and sub.args
        ):
            key = safe_str(sub.args[0])
            if key:
                bucket = reads.setdefault(sub.func.value.id, [])
                if key not in bucket:
                    bucket.append(key)
    return reads
