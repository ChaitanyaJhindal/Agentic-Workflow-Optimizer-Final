"""
Polyglot Prompt Template Grammar & Multi-Language Expression Extractor (`<= 220L`).
Zero third-party dependencies (stdlib `ast`/`re` only) for universal slot preservation,
Python const/concat/f-string/ADK resolution, and apostrophe-safe JS/TS extraction.
"""

from __future__ import annotations

import ast
import re
from typing import Any, Dict, List, Optional, Tuple

_JINJA_EXPR_RE = re.compile(r"\{\{[^}\n]+\}\}")
_JINJA_CTRL_RE = re.compile(r"\{%[\s\S]*?%\}|\{#[\s\S]*?#\}")
_TS_INTERP_RE = re.compile(r"\$\{[A-Za-z_][A-Za-z0-9_.\[\]]*\}")
_RUBY_INTERP_RE = re.compile(r"#\{[A-Za-z_][A-Za-z0-9_.\[\]]*\}")
_PY_SLOT_RE = re.compile(r"(?<!\{)\{[A-Za-z_][A-Za-z0-9_.:!\[\]]*\}(?!\})")
_PRINTF_SLOT_RE = re.compile(r"%(?:\([A-Za-z_][A-Za-z0-9_]*\))?[-+0# ]*\d*(?:\.\d+)?[sdifuxXr]")
_SHELL_VAR_RE = re.compile(r"(?<!\\)\$[A-Za-z_][A-Za-z0-9_]*")
_XML_TAG_RE = re.compile(r"</?[A-Za-z_][A-Za-z0-9_-]*(?:\s[^<>\n]{0,80})?/?>")

_COMBINED_SLOT_RE = re.compile(
    r"(?P<jinja>\{\{[^}\n]+\}\}|\{%[\s\S]*?%\}|\{#[\s\S]*?#\})"
    r"|(?P<ts>\$\{[A-Za-z_][A-Za-z0-9_.\[\]]*\})"
    r"|(?P<ruby>#\{[A-Za-z_][A-Za-z0-9_.\[\]]*\})"
    r"|(?P<py>(?<!\{)\{[A-Za-z_][A-Za-z0-9_.:!\[\]]*\}(?!\}))"
    r"|(?P<printf>%(?:\([A-Za-z_][A-Za-z0-9_]*\))?[-+0# ]*\d*(?:\.\d+)?[sdifuxXr])"
    r"|(?P<shell>(?<!\\)\$[A-Za-z_][A-Za-z0-9_]*)"
)


def extract_structural_tokens(text: str) -> Tuple[List[str], List[str], List[str]]:
    """Return `(value_slots, control_blocks, xml_tags)` found verbatim in `text`."""
    if not text:
        return [], [], []
    slots: List[str] = []
    controls: List[str] = []
    xml_tags: List[str] = []

    for m in _COMBINED_SLOT_RE.finditer(text):
        tok = m.group(0)
        if m.lastgroup == "jinja" and tok.startswith(("{%", "{#")):
            if tok not in controls:
                controls.append(tok)
        elif tok not in slots:
            slots.append(tok)

    for m in _XML_TAG_RE.finditer(text):
        tag = m.group(0)
        if tag not in xml_tags:
            xml_tags.append(tag)
    return slots, controls, xml_tags


def extract_polyglot_slots(text: str) -> List[str]:
    """Return ordered unique template slots across Jinja2/Go/Handlebars/TS/Ruby/Python/printf/Shell."""
    slots, controls, _ = extract_structural_tokens(text)
    out = list(slots)
    for c in controls:
        if c not in out:
            out.append(c)
    return out


def extract_polyglot_slot_names(text: str) -> List[str]:
    """Normalize verbatim slots into clean variable identifiers for `PromptTemplate.dynamic_slot_names`."""
    names: List[str] = []
    for tok in extract_polyglot_slots(text):
        if tok.startswith(("{%", "{#")):
            name = tok[2:-2].strip()
        elif tok.startswith("{{") and tok.endswith("}}"):
            name = tok[2:-2].strip().lstrip(".")
        elif tok.startswith(("${", "#{")) and tok.endswith("}"):
            name = tok[2:-1].strip()
        elif tok.startswith("{") and tok.endswith("}"):
            name = tok[1:-1].strip()
        elif tok.startswith("%("):
            end = tok.find(")")
            name = tok[2:end] if end > 2 else tok
        elif tok.startswith("$"):
            name = tok[1:]
        else:
            name = tok
        if name and name not in names:
            names.append(name)
    return names


def first_dynamic_slot_offset(text: str) -> int:
    """Return char offset of first dynamic template slot in `text` (full length if static)."""
    if not text:
        return 0
    m = _COMBINED_SLOT_RE.search(text)
    return m.start() if m else len(text)


def resolve_python_prompt_expr(node: Optional[ast.AST], consts: Optional[Dict[str, Any]] = None) -> Optional[str]:
    """Resolve Python string constants, module vars, f-strings, `+` concatenations, and `.format()`."""
    if node is None:
        return None
    env = consts or {}
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.Name):
        val = env.get(node.id)
        return str(val) if isinstance(val, str) else None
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
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = resolve_python_prompt_expr(node.left, env)
        right = resolve_python_prompt_expr(node.right, env)
        if left is not None and right is not None:
            return left + right
        return None
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        if node.func.attr == "format":
            return resolve_python_prompt_expr(node.func.value, env)
        if node.func.attr == "join" and len(node.args) == 1 and isinstance(node.args[0], (ast.List, ast.Tuple)):
            sep = resolve_python_prompt_expr(node.func.value, env)
            if sep is not None:
                items = [resolve_python_prompt_expr(elt, env) for elt in node.args[0].elts]
                if all(it is not None for it in items):
                    return sep.join(str(it) for it in items)
    return None


def extract_adk_instruction(kws: Dict[str, ast.AST], consts: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    """Extract `(goal_or_instruction, system_prompt)` honoring singular Google ADK `instruction=`."""
    inst = resolve_python_prompt_expr(kws.get("instruction"), consts) or resolve_python_prompt_expr(
        kws.get("instructions"), consts
    )
    sys_p = (
        resolve_python_prompt_expr(kws.get("system_prompt"), consts)
        or resolve_python_prompt_expr(kws.get("system_instruction"), consts)
        or resolve_python_prompt_expr(kws.get("goal"), consts)
        or inst
    )
    return inst, sys_p


def extract_python_call_prompts(kws: Dict[str, ast.AST], consts: Dict[str, Any]) -> Tuple[str, str]:
    """Extract `(system_prompt, user_prompt)` across OpenAI/Anthropic/Gemini/ADK/raw HTTP calls."""
    sys_parts: List[str] = []
    usr_parts: List[str] = []
    msg_node = kws.get("messages")
    if isinstance(msg_node, (ast.List, ast.Tuple)):
        for elt in msg_node.elts:
            if not isinstance(elt, ast.Dict):
                continue
            kv = {resolve_python_prompt_expr(k, consts): resolve_python_prompt_expr(v, consts) for k, v in zip(elt.keys, elt.values)}
            role = str(kv.get("role") or "").lower()
            content = str(kv.get("content") or "")
            if not content:
                continue
            if role in ("system", "developer"):
                sys_parts.append(content)
            elif role == "user":
                usr_parts.append(content)
    for key in ("system", "system_prompt", "system_instruction", "instruction", "instructions"):
        val = resolve_python_prompt_expr(kws.get(key), consts)
        if val and val not in sys_parts:
            sys_parts.append(val)
    for key in ("prompt", "input", "contents"):
        val = resolve_python_prompt_expr(kws.get(key), consts)
        if val and val not in usr_parts:
            usr_parts.append(val)
    return "\n".join(sys_parts).strip(), "\n".join(usr_parts).strip()


def _collect_local_str_env(fn_node: ast.AST, base_env: Dict[str, Any]) -> Dict[str, Any]:
    env = dict(base_env)
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            val = resolve_python_prompt_expr(sub.value, env)
            if val is not None:
                env[sub.targets[0].id] = val
    return env


def extract_factory_agent_task_prompts(
    tree: ast.Module,
    consts: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    """Extract `(role, goal, backstory, task_prompt)` from factory `create_agent`/`create_task` functions."""
    role: Optional[str] = None
    goal: Optional[str] = None
    backstory: Optional[str] = None
    task_parts: List[str] = []

    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        env = _collect_local_str_env(fn, consts)
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Call):
                continue
            cname = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
            kws = {kw.arg: kw.value for kw in sub.keywords if kw.arg}
            if cname.endswith("Agent"):
                role = role or resolve_python_prompt_expr(kws.get("role"), env)
                goal = goal or resolve_python_prompt_expr(kws.get("goal"), env) or resolve_python_prompt_expr(kws.get("instruction"), env)
                backstory = backstory or resolve_python_prompt_expr(kws.get("backstory"), env)
            elif cname.endswith("Task"):
                desc = resolve_python_prompt_expr(kws.get("description"), env)
                exp = resolve_python_prompt_expr(kws.get("expected_output"), env)
                if desc and desc not in task_parts:
                    task_parts.append(desc)
                if exp and exp not in task_parts:
                    task_parts.append(f"Expected Output: {exp}")
    return role, goal, backstory, "\n".join(task_parts).strip()


def _scan_ts_string_literal(src: str, quote_pos: int) -> Tuple[str, int]:
    """Read a JS/TS quoted/template literal starting at `quote_pos`, ignoring inner mismatched quotes."""
    q = src[quote_pos]
    out: List[str] = []
    i = quote_pos + 1
    n = len(src)
    while i < n:
        ch = src[i]
        if ch == "\\":
            if i + 1 < n:
                nxt = src[i + 1]
                out.append({"n": "\n", "t": "\t", "r": "\r"}.get(nxt, nxt))
                i += 2
                continue
        if ch == q:
            return "".join(out), i + 1
        out.append(ch)
        i += 1
    return "".join(out), n


def _extract_ts_key_value(snippet: str, key_pattern: str) -> str:
    pat = re.compile(rf"\b(?:{key_pattern})\s*:\s*(['\"`])")
    for m in pat.finditer(snippet):
        val, _ = _scan_ts_string_literal(snippet, m.start(1))
        if val.strip():
            return val
    return ""


def extract_ts_call_prompts(snippet: str) -> Tuple[str, str]:
    """Apostrophe-safe extraction of `(system_prompt, user_prompt)` from a JS/TS LLM call snippet."""
    sys_parts: List[str] = []
    usr_parts: List[str] = []

    sys_direct = _extract_ts_key_value(snippet, r"system|systemInstruction|instructions")
    if sys_direct:
        sys_parts.append(sys_direct)
    usr_direct = _extract_ts_key_value(snippet, r"prompt")
    if usr_direct:
        usr_parts.append(usr_direct)

    msg_pat = re.compile(r"role\s*:\s*(['\"])(system|developer|user)\1\s*,\s*content\s*:\s*(['\"`])")
    for m in msg_pat.finditer(snippet):
        role = m.group(2)
        val, _ = _scan_ts_string_literal(snippet, m.start(3))
        if not val.strip():
            continue
        if role in ("system", "developer") and val not in sys_parts:
            sys_parts.append(val)
        elif role == "user" and val not in usr_parts:
            usr_parts.append(val)

    return "\n".join(sys_parts).strip(), "\n".join(usr_parts).strip()


def _collect_local_str_env(fn_node: ast.AST, base_env: Dict[str, Any]) -> Dict[str, Any]:
    env = dict(base_env)
    for sub in ast.walk(fn_node):
        if isinstance(sub, ast.Assign) and len(sub.targets) == 1 and isinstance(sub.targets[0], ast.Name):
            val = resolve_python_prompt_expr(sub.value, env)
            if val is not None:
                env[sub.targets[0].id] = val
    return env


def extract_factory_agent_task_prompts(
    tree: ast.Module,
    consts: Dict[str, Any],
) -> Tuple[Optional[str], Optional[str], Optional[str], str]:
    """Extract `(role, goal, backstory, task_prompt)` from factory `create_agent`/`create_task` functions."""
    role: Optional[str] = None
    goal: Optional[str] = None
    backstory: Optional[str] = None
    task_parts: List[str] = []

    for fn in tree.body:
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        env = _collect_local_str_env(fn, consts)
        for sub in ast.walk(fn):
            if not isinstance(sub, ast.Call):
                continue
            cname = sub.func.id if isinstance(sub.func, ast.Name) else (sub.func.attr if isinstance(sub.func, ast.Attribute) else "")
            kws = {kw.arg: kw.value for kw in sub.keywords if kw.arg}
            if cname.endswith("Agent"):
                role = role or resolve_python_prompt_expr(kws.get("role"), env)
                goal = goal or resolve_python_prompt_expr(kws.get("goal"), env) or resolve_python_prompt_expr(kws.get("instruction"), env)
                backstory = backstory or resolve_python_prompt_expr(kws.get("backstory"), env)
            elif cname.endswith("Task"):
                desc = resolve_python_prompt_expr(kws.get("description"), env)
                exp = resolve_python_prompt_expr(kws.get("expected_output"), env)
                if desc and desc not in task_parts:
                    task_parts.append(desc)
                if exp and exp not in task_parts:
                    task_parts.append(f"Expected Output: {exp}")
    return role, goal, backstory, "\n".join(task_parts).strip()
