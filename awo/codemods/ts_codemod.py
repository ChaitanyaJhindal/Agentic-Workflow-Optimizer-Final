"""
TypeScript / JavaScript Codemods for OpenAI Node SDK, Anthropic TS SDK, and Vercel AI SDK.
Supports model routing swap, prompt rewrite, and `baseURL` proxy injection with brace-balance validation.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from awo.codemods.python_codemod import CodemodResult, build_unified_diff


def _balanced_braces(src: str) -> bool:
    depth_curly = 0
    depth_paren = 0
    in_str: str | None = None
    escaped = False
    for ch in src:
        if escaped:
            escaped = False
            continue
        if ch == "\\":
            escaped = True
            continue
        if in_str:
            if ch == in_str:
                in_str = None
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
        elif ch == "{":
            depth_curly += 1
        elif ch == "}":
            depth_curly -= 1
        elif ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        if depth_curly < 0 or depth_paren < 0:
            return False
    return depth_curly == 0 and depth_paren == 0


def apply_ts_codemods(
    source: str,
    specs: List[Dict[str, Any]],
    *,
    file_path: str = "workflow.ts",
) -> CodemodResult:
    updated = source
    applied: List[Dict[str, Any]] = []

    for sp in specs:
        stype = sp.get("type")
        if stype == "model_swap":
            from_m = sp.get("from_model")
            to_m = sp.get("to_model") or sp.get("canonical_slug")
            if not to_m:
                continue
            pat = (
                re.compile(rf"(\bmodel\s*:\s*['\"`]){re.escape(str(from_m))}(['\"`])")
                if from_m
                else re.compile(r"(\bmodel\s*:\s*['\"`])[^'\"`]+(['\"`])")
            )
            new_text, cnt = pat.subn(rf"\g<1>{to_m}\g<2>", updated, count=1)
            if cnt > 0:
                updated = new_text
                applied.append(sp)

        elif stype == "prompt_rewrite":
            orig_p = str(sp.get("original_prompt") or "")
            opt_p = str(sp.get("optimized_prompt") or "")
            if orig_p and opt_p and orig_p in updated:
                updated = updated.replace(orig_p, opt_p, 1)
                applied.append(sp)

        elif stype == "inject_proxy_base_url":
            proxy_url = str(sp.get("proxy_url") or "http://127.0.0.1:8100/v1")
            if "baseURL" not in updated:
                # Transform `new OpenAI()` or `new OpenAI({ ... })` cleanly
                pat_empty = re.compile(r"new\s+OpenAI\(\s*\)")
                new_text, cnt = pat_empty.subn(
                    f"new OpenAI({{ baseURL: {json.dumps(proxy_url)} }})",
                    updated,
                    count=1,
                )
                if cnt == 0:
                    pat_obj = re.compile(r"(new\s+OpenAI\(\s*\{)")
                    new_text, cnt = pat_obj.subn(
                        rf"\g<1> baseURL: {json.dumps(proxy_url)},",
                        updated,
                        count=1,
                    )
                if cnt > 0:
                    updated = new_text
                    applied.append(sp)

    valid = _balanced_braces(updated)
    if not valid:
        return CodemodResult(
            file_path=file_path,
            modified=False,
            original_source=source,
            modified_source=source,
            syntax_valid=False,
            error="TS/JS post-codemod brace/paren balance failed.",
        )

    modified = updated != source
    return CodemodResult(
        file_path=file_path,
        modified=modified,
        original_source=source,
        modified_source=updated,
        unified_diff=build_unified_diff(source, updated, file_path) if modified else "",
        applied_specs=applied,
        syntax_valid=True,
    )
