"""
Lossless Python Codemods using LibCST.
Preserves comments, formatting, and docstrings while applying model routing swaps,
prompt compression rewrites, OpenAI/Groq proxy `base_url` injection, and def-use projection.
"""

from __future__ import annotations

import ast
import difflib
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import libcst as cst
from pydantic import BaseModel, Field


class CodemodResult(BaseModel):
    file_path: str
    modified: bool
    original_source: str
    modified_source: str
    unified_diff: str = ""
    applied_specs: List[Dict[str, Any]] = Field(default_factory=list)
    syntax_valid: bool = True
    error: Optional[str] = None


def build_unified_diff(original: str, updated: str, file_path: str) -> str:
    if original == updated:
        return ""
    lines = difflib.unified_diff(
        original.splitlines(keepends=True),
        updated.splitlines(keepends=True),
        fromfile=f"a/{file_path}",
        tofile=f"b/{file_path}",
        lineterm="",
    )
    return "".join(lines)


class _PythonOptimizationTransformer(cst.CSTTransformer):
    """Scoped LibCST transformer preserving formatting & comments."""

    def __init__(self, specs: List[Dict[str, Any]]):
        super().__init__()
        self.specs = specs
        self.applied: List[Dict[str, Any]] = []
        self._fn_stack: List[str] = []
        self._cls_stack: List[str] = []

        self.model_swaps = [s for s in specs if s.get("type") == "model_swap"]
        self.prompt_rewrites = [s for s in specs if s.get("type") == "prompt_rewrite"]
        self.proxy_injects = [s for s in specs if s.get("type") == "inject_proxy_base_url"]

    def visit_ClassDef(self, node: cst.ClassDef) -> Optional[bool]:
        self._cls_stack.append(node.name.value)
        return True

    def leave_ClassDef(self, original_node: cst.ClassDef, updated_node: cst.ClassDef) -> cst.ClassDef:
        if self._cls_stack:
            self._cls_stack.pop()
        return updated_node

    def visit_FunctionDef(self, node: cst.FunctionDef) -> Optional[bool]:
        self._fn_stack.append(node.name.value)
        return True

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.FunctionDef:
        if self._fn_stack:
            self._fn_stack.pop()
        return updated_node

    def _cur_fn(self) -> Optional[str]:
        return self._fn_stack[-1] if self._fn_stack else None

    def _prompt_node_matches(self, sp: Dict[str, Any]) -> bool:
        cur_fn = self._cur_fn()
        if cur_fn is None:
            return True
        aliases = {str(a) for a in ([sp.get("node_id"), *(sp.get("node_aliases") or [])]) if a}
        if not aliases:
            return True
        cur_full = f"{self._cls_stack[-1]}.{cur_fn}" if self._cls_stack else cur_fn
        return cur_fn in aliases or cur_full in aliases

    @staticmethod
    def _unquote(expr: cst.BaseExpression) -> Optional[str]:
        if isinstance(expr, cst.SimpleString):
            try:
                val = ast.literal_eval(expr.value)
                return val if isinstance(val, str) else None
            except Exception:
                return None
        if isinstance(expr, cst.ConcatenatedString):
            left = _PythonOptimizationTransformer._unquote(expr.left)
            right = _PythonOptimizationTransformer._unquote(expr.right)
            return (left + right) if (left is not None and right is not None) else None
        return None

    def _match_model_swap(self, cur_m: Optional[str]) -> Optional[str]:
        cur_fn = self._cur_fn()
        for sp in self.model_swaps:
            target_node = sp.get("node_id")
            from_m = sp.get("from_model")
            to_m = sp.get("to_model") or sp.get("canonical_slug")
            if not to_m:
                continue
            node_ok = (target_node is None) or (cur_fn is None) or (cur_fn == target_node)
            model_ok = (from_m is None) or (cur_m == from_m)
            if node_ok and model_ok and cur_m != to_m:
                self.applied.append(sp)
                return str(to_m)
        return None

    def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.Call:
        # 1. Inject base_url into OpenAI(...) / AsyncOpenAI(...) / Groq(...) when requested
        if self.proxy_injects and isinstance(updated_node.func, (cst.Name, cst.Attribute)):
            fn_name = (
                updated_node.func.value
                if isinstance(updated_node.func, cst.Name)
                else updated_node.func.attr.value
            )
            if fn_name in ("OpenAI", "AsyncOpenAI", "Groq"):
                has_base = any(a.keyword and a.keyword.value == "base_url" for a in updated_node.args)
                if not has_base:
                    spec = self.proxy_injects[0]
                    proxy_url = str(spec.get("proxy_url") or "http://127.0.0.1:8100/v1")
                    new_arg = cst.Arg(
                        keyword=cst.Name("base_url"),
                        value=cst.SimpleString(repr(proxy_url)),
                        equal=cst.AssignEqual(
                            whitespace_before=cst.SimpleWhitespace(""),
                            whitespace_after=cst.SimpleWhitespace(""),
                        ),
                    )
                    self.applied.append(spec)
                    return updated_node.with_changes(args=[*updated_node.args, new_arg])

        # 2. Rewrite `model="..."` inside Call keywords matching node_id or from_model
        if self.model_swaps:
            new_args = list(updated_node.args)
            changed = False
            for idx, arg in enumerate(new_args):
                if not arg.keyword or arg.keyword.value != "model":
                    continue
                new_m = self._match_model_swap(self._unquote(arg.value))
                if new_m is not None:
                    new_args[idx] = arg.with_changes(value=cst.SimpleString(repr(new_m)))
                    changed = True
            if changed:
                return updated_node.with_changes(args=new_args)

        return updated_node

    def leave_DictElement(
        self, original_node: cst.DictElement, updated_node: cst.DictElement
    ) -> cst.DictElement:
        if not self.model_swaps:
            return updated_node
        if self._unquote(updated_node.key) != "model":
            return updated_node
        new_m = self._match_model_swap(self._unquote(updated_node.value))
        if new_m is not None:
            return updated_node.with_changes(value=cst.SimpleString(repr(new_m)))
        return updated_node

    def _rewrite_str_match(self, raw_val: str) -> Optional[str]:
        for sp in self.prompt_rewrites:
            orig_p, opt_p = sp.get("original_prompt"), sp.get("optimized_prompt")
            if not orig_p or not opt_p or not self._prompt_node_matches(sp):
                continue
            if raw_val.strip() == str(orig_p).strip():
                self.applied.append(sp)
                return str(opt_p)
        return None

    def leave_SimpleString(
        self, original_node: cst.SimpleString, updated_node: cst.SimpleString
    ) -> cst.SimpleString:
        if not self.prompt_rewrites:
            return updated_node
        raw_val = self._unquote(updated_node)
        new_p = self._rewrite_str_match(raw_val) if raw_val is not None else None
        return cst.SimpleString(repr(new_p)) if new_p is not None else updated_node

    def leave_ConcatenatedString(
        self, original_node: cst.ConcatenatedString, updated_node: cst.ConcatenatedString
    ) -> cst.BaseExpression:
        if not self.prompt_rewrites:
            return updated_node
        raw_val = self._unquote(updated_node)
        new_p = self._rewrite_str_match(raw_val) if raw_val is not None else None
        return cst.SimpleString(repr(new_p)) if new_p is not None else updated_node

    def leave_FormattedString(
        self, original_node: cst.FormattedString, updated_node: cst.FormattedString
    ) -> cst.BaseExpression:
        if not self.prompt_rewrites:
            return updated_node
        raw_parts: List[str] = []
        fvals: List[Tuple[str, cst.FormattedStringExpression]] = []
        mod = cst.Module([])
        for part in updated_node.parts:
            if isinstance(part, cst.FormattedStringText):
                raw_parts.append(part.value)
            elif isinstance(part, cst.FormattedStringExpression):
                tok = "{" + mod.code_for_node(part.expression) + "}"
                raw_parts.append(tok)
                fvals.append((tok, part))
            else:
                return updated_node
        opt_p = self._rewrite_str_match("".join(raw_parts))
        if opt_p is None:
            return updated_node
        rem = opt_p
        new_parts: List[cst.BaseFormattedStringContent] = []
        for tok, fv in fvals:
            if tok not in rem:
                return updated_node
            head, rem = rem.split(tok, 1)
            if head:
                new_parts.append(cst.FormattedStringText(head.replace("{", "{{").replace("}", "}}")))
            new_parts.append(fv)
        if rem:
            new_parts.append(cst.FormattedStringText(rem.replace("{", "{{").replace("}", "}}")))
        return updated_node.with_changes(parts=new_parts)


def apply_python_codemods(
    source: str,
    specs: List[Dict[str, Any]],
    *,
    file_path: str = "workflow.py",
) -> CodemodResult:
    """Apply LibCST codemods cleanly and verify `ast.parse` before returning diff."""
    try:
        tree = cst.parse_module(source)
    except Exception as exc:
        return CodemodResult(
            file_path=file_path,
            modified=False,
            original_source=source,
            modified_source=source,
            syntax_valid=False,
            error=f"LibCST parse error: {exc}",
        )

    tx = _PythonOptimizationTransformer(specs)
    updated_tree = tree.visit(tx)
    new_source = updated_tree.code

    try:
        ast.parse(new_source, filename=file_path)
    except SyntaxError as exc:
        return CodemodResult(
            file_path=file_path,
            modified=False,
            original_source=source,
            modified_source=source,
            syntax_valid=False,
            error=f"Post-codemod syntax validation failed: {exc}",
        )

    modified = new_source != source
    return CodemodResult(
        file_path=file_path,
        modified=modified,
        original_source=source,
        modified_source=new_source,
        unified_diff=build_unified_diff(source, new_source, file_path) if modified else "",
        applied_specs=tx.applied,
        syntax_valid=True,
    )


_ADVISORY_SPEC_TYPES = frozenset({
    "consolidate_nodes",
    "parallelize_wave",
    "parallelize_loop_bounded",
    "parallelize_adjacent_io",
    "background_offload_response",
    "flatten_nested_pool",
    "speculative_readonly_overlap",
})


def apply_codemods_to_repo(
    repo_dir: str | Path,
    specs: List[Dict[str, Any]],
) -> List[CodemodResult]:
    """Generate lossless codemod patches across matching files inside `repo_dir`."""
    from awo.codemods.prompt_file_patcher import dispatch_repo_file_codemod

    root = Path(repo_dir).resolve()
    results: List[CodemodResult] = []
    if root.is_file():
        matched = [
            sp for sp in specs
            if not sp.get("source_file") or Path(str(sp["source_file"])).name == root.name
        ]
        res = dispatch_repo_file_codemod(root, root.name, matched) if matched else None
        if res is not None:
            results.append(res)
        return results

    by_file: Dict[str, List[Dict[str, Any]]] = {}
    global_specs: List[Dict[str, Any]] = []
    for sp in specs:
        if sp.get("type") in _ADVISORY_SPEC_TYPES:
            continue
        sfs = ([sp["source_file"]] if sp.get("source_file") else []) or list(sp.get("source_files") or [])
        if sfs:
            for item_sf in sfs:
                if item_sf:
                    by_file.setdefault(str(item_sf).replace("\\", "/"), []).append(sp)
        else:
            global_specs.append(sp)

    target_files = sorted(by_file.keys())
    if not target_files and global_specs:
        for p in sorted(root.rglob("*.py")):
            if not any(part in (".venv", "__pycache__", ".git", "node_modules") for part in p.parts):
                by_file[str(p.relative_to(root)).replace("\\", "/")] = list(global_specs)
        target_files = sorted(by_file.keys())

    for rel in target_files:
        fp = (root / rel).resolve()
        if not fp.is_file():
            continue
        res = dispatch_repo_file_codemod(fp, rel, by_file[rel] + global_specs)
        if res is not None:
            results.append(res)

    return results
