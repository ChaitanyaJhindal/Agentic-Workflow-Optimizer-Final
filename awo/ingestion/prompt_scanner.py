"""
Framework-Agnostic Prompt, Skill & Polyglot Source Scanner:
Extracts standalone prompt templates (YAML, JSON, TOML, Markdown, Jinja, TXT) and
LLM calls from polyglot languages (Go, Java, Rust, Ruby, C#, PHP, Swift, Kotlin).
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any, List

import yaml

from awo.ingestion.shared import build_prompt_template, is_validation_name
from awo.ir.models import AgentNode, ModelConfig

_SKIP_CONFIG_NAMES = frozenset({
    "workflow.json",
    "package.json",
    "package-lock.json",
    "tsconfig.json",
    "pyproject.toml",
    "cargo.toml",
    "requirements.txt",
    "workflow_evidence.json",
})
_PROMPT_KEYS = ("system_prompt", "system", "developer", "prompt", "instructions", "template")
_DIRECTIVE_HINTS = (
    "you are ",
    "critical rules",
    "mandatory",
    "return json",
    "return valid json",
    "system prompt",
    "your role is",
)
_POLYGLOT_CODE_EXTS = frozenset({".go", ".java", ".rb", ".rs", ".cs", ".php", ".swift", ".kt"})
_POLYGLOT_MODEL_RE = re.compile(
    r"""["']((?:openai/|anthropic/|google/|meta-llama/|deepseek/|qwen/)?(?:gpt-4o(?:-[a-z0-9.]+)?|gpt-4\.1(?:-[a-z0-9.]+)?|gpt-5(?:-[a-z0-9.]+)?|gpt-oss-(?:120b|20b)|claude-[a-z0-9.-]+|gemini-[0-9.]+-[a-z0-9.-]+|llama-[0-9.]+-[a-z0-9.-]+|deepseek-[a-z0-9.-]+|mistral-[a-z0-9.-]+|qwen[a-z0-9.-]*))["']""",
    re.IGNORECASE,
)
_POLYGLOT_ENDPOINT_RE = re.compile(
    r"(openrouter\.ai|api\.openai\.com|api\.anthropic\.com|api\.groq\.com|generativelanguage\.googleapis\.com)",
    re.IGNORECASE,
)
_QUOTED_PROMPT_RE = re.compile(r'(?:"""([\s\S]{40,24000})"""|```[\s\S]*?```|["`\']([^"`\']{40,24000})["`\'])')


def _is_trace_or_report_doc(doc: Any, name_low: str) -> bool:
    if any(tok in name_low for tok in ("trace", "report", "lock", "schema", "catalog", "package")):
        if isinstance(doc, dict) and any(k in doc for k in ("resourceSpans", "agent_executions", "run_id", "optimization_candidates")):
            return True
        if name_low.endswith("_report.json") or "report" in name_low:
            return True
    if isinstance(doc, dict) and ("resourceSpans" in doc or "agent_executions" in doc or "spans" in doc):
        return True
    if isinstance(doc, list) and doc and isinstance(doc[0], dict) and ("trace_id" in doc[0] or "run_id" in doc[0]):
        return True
    return False


def _collect_yaml_json_prompts(obj: Any, rel_path: str, prefix: str = "", key_path: str = "", fmt: str = "") -> List[AgentNode]:
    nodes: List[AgentNode] = []
    if isinstance(obj, dict):
        matched_text = ""
        matched_key = ""
        for k in _PROMPT_KEYS:
            val = obj.get(k)
            if isinstance(val, str) and len(val.strip()) >= 40:
                matched_text = val.strip()
                matched_key = f"{key_path}.{k}" if key_path else str(k)
                break
        if matched_text:
            nid = str(obj.get("node_id") or obj.get("agent_id") or obj.get("name") or prefix or Path(rel_path).stem)
            model_id = str(obj.get("model") or obj.get("model_id") or "openai/gpt-oss-120b")
            role = obj.get("role") if isinstance(obj.get("role"), str) else None
            goal = obj.get("goal") if isinstance(obj.get("goal"), str) else None
            nodes.append(
                AgentNode(
                    node_id=nid,
                    label=role or nid,
                    framework="prompt_config",
                    kind="prompt_template",
                    model=ModelConfig(provider="unknown", model_id=model_id),
                    prompt=build_prompt_template(system_prompt=matched_text, role=role, goal=goal),
                    source_file=rel_path,
                    start_line=1,
                    end_line=max(1, len(matched_text.splitlines())),
                    call_site_id=f"{rel_path}:config:{nid}",
                    is_validation_gate=is_validation_name(nid, matched_text[:300]),
                    metadata={"prompt_forensics": {"prompt_key_path": matched_key, "format": fmt}},
                )
            )
            return nodes

        for k, v in obj.items():
            nxt = f"{prefix}_{k}" if prefix else str(k)
            nxt_kp = f"{key_path}.{k}" if key_path else str(k)
            if isinstance(v, str) and len(v.strip()) >= 80 and (
                any(h in k.lower() for h in ("prompt", "instruction", "system", "validator", "analyst", "judge", "rewriter"))
                or any(d in v.lower() for d in _DIRECTIVE_HINTS)
            ):
                nid = str(k)
                nodes.append(
                    AgentNode(
                        node_id=nid,
                        label=nid,
                        framework="prompt_config",
                        kind="prompt_template",
                        model=ModelConfig(provider="unknown", model_id="openai/gpt-oss-120b"),
                        prompt=build_prompt_template(system_prompt=v.strip()),
                        source_file=rel_path,
                        start_line=1,
                        end_line=max(1, len(v.splitlines())),
                        call_site_id=f"{rel_path}:key:{nid}",
                        is_validation_gate=is_validation_name(nid, v[:300]),
                        metadata={"prompt_forensics": {"prompt_key_path": nxt_kp, "format": fmt}},
                    )
                )
            elif isinstance(v, (dict, list)):
                nodes.extend(_collect_yaml_json_prompts(v, rel_path, nxt, nxt_kp, fmt))
    elif isinstance(obj, list):
        for idx, item in enumerate(obj[:50]):
            if isinstance(item, dict):
                nodes.extend(
                    _collect_yaml_json_prompts(
                        item,
                        rel_path,
                        f"{prefix}_{idx}" if prefix else f"item_{idx}",
                        f"{key_path}[{idx}]",
                        fmt,
                    )
                )
    return nodes


def _scan_generic_code_file(raw: str, file_path: Path, rel_path: str) -> List[AgentNode]:
    model_m = _POLYGLOT_MODEL_RE.search(raw)
    endpoint_m = _POLYGLOT_ENDPOINT_RE.search(raw)
    if not model_m and not endpoint_m:
        return []
    model_id = model_m.group(1) if model_m else "openai/gpt-oss-120b"
    ep = (endpoint_m.group(1).lower() if endpoint_m else "")
    prov = "openrouter" if ("openrouter" in ep or "/" in model_id) else (
        "anthropic" if "anthropic" in ep or "claude" in model_id.lower() else (
            "groq" if "groq" in ep else "openai"
        )
    )
    prompts = [
        (m.group(1) or m.group(2) or "").strip()
        for m in _QUOTED_PROMPT_RE.finditer(raw)
        if (m.group(1) or m.group(2)) and "http://" not in (m.group(1) or m.group(2) or "") and "https://" not in (m.group(1) or m.group(2) or "")
    ]
    sys_prompt = max(prompts, key=len) if prompts else ""
    nid = f"{file_path.stem}_llm"
    return [
        AgentNode(
            node_id=nid,
            label=file_path.stem,
            framework=f"polyglot_{file_path.suffix.lstrip('.')}",
            kind="llm_call",
            model=ModelConfig(provider=prov, model_id=model_id),
            prompt=build_prompt_template(system_prompt=sys_prompt),
            source_file=rel_path,
            start_line=1,
            end_line=max(1, len(raw.splitlines())),
            call_site_id=f"{rel_path}:polyglot:{nid}",
            is_validation_gate=is_validation_name(nid, sys_prompt[:300]),
            metadata={"prompt_forensics": {"additional_prompts": prompts[1:5], "format": file_path.suffix.lstrip(".")}} if len(prompts) > 1 else {"prompt_forensics": {"format": file_path.suffix.lstrip(".")}},
        )
    ]


def scan_prompt_file(file_path: Path, rel_path: str) -> List[AgentNode]:
    """Extract prompt templates and polyglot LLM call sites from arbitrary text/config/code files."""
    name_low = file_path.name.lower()
    if name_low in _SKIP_CONFIG_NAMES:
        return []

    raw = file_path.read_text(encoding="utf-8", errors="replace")
    if not raw.strip():
        return []

    suf = file_path.suffix.lower()
    if suf in (".yaml", ".yml"):
        try:
            doc = yaml.safe_load(raw)
        except Exception:
            return []
        if _is_trace_or_report_doc(doc, name_low):
            return []
        return _collect_yaml_json_prompts(doc, rel_path, fmt=suf.lstrip("."))

    if suf == ".json":
        try:
            doc = json.loads(raw)
        except Exception:
            return []
        if _is_trace_or_report_doc(doc, name_low):
            return []
        return _collect_yaml_json_prompts(doc, rel_path, fmt="json")

    if suf == ".toml":
        try:
            doc = tomllib.loads(raw)
        except Exception:
            return []
        return _collect_yaml_json_prompts(doc, rel_path, fmt="toml")

    if suf in _POLYGLOT_CODE_EXTS:
        return _scan_generic_code_file(raw, file_path, rel_path)

    if suf in (".md", ".txt", ".prompt", ".jinja", ".j2"):
        rel_low = rel_path.lower()
        low = raw.lower()
        is_template_ext = suf in (".prompt", ".jinja", ".j2")
        is_prompt_path = is_template_ext or any(tok in rel_low for tok in ("prompt", "skill", "agent", "system"))
        has_directive = any(d in low for d in _DIRECTIVE_HINTS)
        min_len = 40 if is_template_ext else 120
        if len(raw.strip()) >= min_len and (is_prompt_path or has_directive):
            nid = file_path.stem
            return [
                AgentNode(
                    node_id=nid,
                    label=nid,
                    framework="prompt_template" if is_template_ext else "markdown_prompt",
                    kind="prompt_template",
                    model=ModelConfig(provider="unknown", model_id="openai/gpt-oss-120b"),
                    prompt=build_prompt_template(system_prompt=raw.strip()[:32000]),
                    source_file=rel_path,
                    start_line=1,
                    end_line=max(1, len(raw.splitlines())),
                    call_site_id=f"{rel_path}:doc:{nid}",
                    is_validation_gate=is_validation_name(nid, raw[:300]),
                    metadata={"prompt_forensics": {"format": suf.lstrip("."), "full_char_len": len(raw.strip())}},
                )
            ]
    return []
