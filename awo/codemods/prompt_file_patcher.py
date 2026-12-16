"""
Polyglot External Prompt File Patcher (`<= 195L`):
Applies verified `prompt_rewrite` patches to standalone `.yaml/.yml`, `.json`, `.toml`,
`.md/.txt/.prompt/.jinja/.j2` artifacts while preserving polyglot template slots & syntax.
"""

from __future__ import annotations

import json
import re
import tomllib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import yaml

from awo.ingestion.prompt_polyglot import extract_structural_tokens

EXTERNAL_PROMPT_EXTS = frozenset({".yaml", ".yml", ".json", ".toml", ".md", ".txt", ".prompt", ".jinja", ".j2"})


def _slots_intact(orig_p: str, opt_p: str) -> bool:
    r_s, r_c, r_x = extract_structural_tokens(orig_p)
    c_s, c_c, c_x = extract_structural_tokens(opt_p)
    return set(r_s).issubset(set(c_s)) and set(r_c).issubset(set(c_c)) and set(r_x).issubset(set(c_x))


def _patch_structured_obj(obj: Any, orig_p: str, opt_p: str, key_path: str = "", cur_path: str = "") -> Tuple[Any, bool]:
    if isinstance(obj, dict):
        changed = False
        for k, v in obj.items():
            nxt_p = f"{cur_path}.{k}" if cur_path else str(k)
            if isinstance(v, str) and (not key_path or nxt_p == key_path) and v.strip() == orig_p.strip():
                obj[k] = opt_p
                return obj, True
            if isinstance(v, (dict, list)):
                new_v, hit = _patch_structured_obj(v, orig_p, opt_p, key_path, nxt_p)
                if hit:
                    obj[k] = new_v
                    return obj, True
        return obj, changed
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            nxt_p = f"{cur_path}[{idx}]"
            if isinstance(item, str) and (not key_path or nxt_p == key_path) and item.strip() == orig_p.strip():
                obj[idx] = opt_p
                return obj, True
            if isinstance(item, (dict, list)):
                new_item, hit = _patch_structured_obj(item, orig_p, opt_p, key_path, nxt_p)
                if hit:
                    obj[idx] = new_item
                    return obj, True
    return obj, False


def _replace_yaml_block_preserving_layout(source: str, orig_p: str, opt_p: str) -> Optional[str]:
    """Replace an exact YAML indented `|` block or plain substring without stripping comments."""
    orig_lines = orig_p.strip().splitlines()
    if len(orig_lines) >= 2:
        src_lines = source.splitlines(keepends=True)
        n = len(orig_lines)
        for i in range(0, len(src_lines) - n + 1):
            chunk = [src_lines[i + j].strip() for j in range(n)]
            if chunk == [ln.strip() for ln in orig_lines]:
                first_raw = src_lines[i]
                indent = first_raw[: len(first_raw) - len(first_raw.lstrip(" \t"))]
                nl = "\n" if not first_raw.endswith("\r\n") else "\r\n"
                repl = [f"{indent}{ln}{nl}" if ln.strip() else nl for ln in opt_p.strip().splitlines()]
                return "".join([*src_lines[:i], *repl, *src_lines[i + n :]])
    if orig_p.strip() in source:
        return source.replace(orig_p.strip(), opt_p.strip(), 1)
    return None


def _replace_toml_literal(source: str, orig_p: str, opt_p: str) -> Optional[str]:
    if orig_p.strip() in source:
        esc = opt_p.strip().replace('"""', '\\"""')
        cand = source.replace(orig_p.strip(), esc, 1)
        try:
            tomllib.loads(cand)
            return cand
        except Exception:
            pass
    pat = re.compile(r'("""|\'\'\'|"|\')([\s\S]*?)\1')
    for m in pat.finditer(source):
        if m.group(2).strip() == orig_p.strip():
            q = m.group(1)
            body = opt_p.strip().replace("\\", "\\\\") if q in ('"', "'") else opt_p.strip().replace(q, "\\" + q)
            if q in ('"', "'"):
                body = body.replace("\n", "\\n")
            cand = source[: m.start(2)] + body + source[m.end(2) :]
            try:
                tomllib.loads(cand)
                return cand
            except Exception:
                continue
    return None


def apply_external_prompt_patch(
    file_path: Path,
    rel_path: str,
    specs: List[Dict[str, Any]],
) -> Optional[Any]:
    """Generate unified diff CodemodResult for external prompt templates & config files."""
    from awo.codemods.python_codemod import CodemodResult, build_unified_diff

    suf = file_path.suffix.lower()
    if suf not in EXTERNAL_PROMPT_EXTS or not file_path.is_file():
        return None
    rewrites = [s for s in specs if s.get("type") == "prompt_rewrite"]
    if not rewrites:
        return None

    source = file_path.read_text(encoding="utf-8", errors="replace")
    updated = source
    applied: List[Dict[str, Any]] = []

    for sp in rewrites:
        orig_p = str(sp.get("original_prompt") or "")
        opt_p = str(sp.get("optimized_prompt") or "")
        key_path = str(sp.get("prompt_key_path") or "")
        if not orig_p or not opt_p or orig_p == opt_p or not _slots_intact(orig_p, opt_p):
            continue

        if suf in (".yaml", ".yml"):
            cand_raw = _replace_yaml_block_preserving_layout(updated, orig_p, opt_p)
            if cand_raw is not None:
                try:
                    yaml.safe_load(cand_raw)
                    updated = cand_raw
                    applied.append(sp)
                    continue
                except Exception:
                    pass
            try:
                doc = yaml.safe_load(updated)
                patched, hit = _patch_structured_obj(doc, orig_p, opt_p, key_path)
                if hit:
                    dumped = yaml.safe_dump(patched, sort_keys=False, allow_unicode=True)
                    yaml.safe_load(dumped)
                    updated = dumped
                    applied.append(sp)
            except Exception as exc:
                return CodemodResult(file_path=rel_path, modified=False, original_source=source, modified_source=source, syntax_valid=False, error=str(exc))

        elif suf == ".json":
            try:
                doc = json.loads(updated)
                patched, hit = _patch_structured_obj(doc, orig_p, opt_p, key_path)
                if hit:
                    dumped = json.dumps(patched, indent=2, ensure_ascii=False) + "\n"
                    json.loads(dumped)
                    updated = dumped
                    applied.append(sp)
            except Exception as exc:
                return CodemodResult(file_path=rel_path, modified=False, original_source=source, modified_source=source, syntax_valid=False, error=str(exc))

        elif suf == ".toml":
            cand_raw = _replace_toml_literal(updated, orig_p, opt_p)
            if cand_raw is not None:
                updated = cand_raw
                applied.append(sp)

        elif suf in (".md", ".txt", ".prompt", ".jinja", ".j2"):
            if orig_p in updated:
                updated = updated.replace(orig_p, opt_p, 1)
                applied.append(sp)
            elif orig_p.strip() in updated:
                updated = updated.replace(orig_p.strip(), opt_p.strip(), 1)
                applied.append(sp)

    modified = updated != source
    if not modified:
        return None
    return CodemodResult(
        file_path=rel_path,
        modified=True,
        original_source=source,
        modified_source=updated,
        unified_diff=build_unified_diff(source, updated, rel_path),
        applied_specs=applied,
        syntax_valid=True,
    )


def dispatch_repo_file_codemod(fp: Path, rel: str, file_specs: List[Dict[str, Any]]) -> Optional[Any]:
    """Dispatch a single repo file to Python LibCST, TS/JS, or external prompt patcher cleanly."""
    from awo.codemods.python_codemod import apply_python_codemods
    from awo.codemods.ts_codemod import apply_ts_codemods

    suf = fp.suffix.lower()
    if suf == ".py":
        return apply_python_codemods(fp.read_text(encoding="utf-8", errors="replace"), file_specs, file_path=rel)
    if suf in (".ts", ".tsx", ".js", ".mjs"):
        return apply_ts_codemods(fp.read_text(encoding="utf-8", errors="replace"), file_specs, file_path=rel)
    if suf in EXTERNAL_PROMPT_EXTS:
        return apply_external_prompt_patch(fp, rel, file_specs)
    return None
