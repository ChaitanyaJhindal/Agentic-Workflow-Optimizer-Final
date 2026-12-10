"""Lossless polyglot codemod engine for Python (LibCST) and TypeScript/JavaScript."""

from awo.codemods.python_codemod import CodemodResult, apply_codemods_to_repo, apply_python_codemods
from awo.codemods.ts_codemod import apply_ts_codemods

__all__ = [
    "CodemodResult",
    "apply_codemods_to_repo",
    "apply_python_codemods",
    "apply_ts_codemods",
]
