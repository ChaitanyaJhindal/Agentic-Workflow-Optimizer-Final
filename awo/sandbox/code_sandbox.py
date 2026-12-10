"""
Isolated Temporary Code Sandbox:
Copies target repo to an isolated temp workspace, applies CodemodResults cleanly,
proves original directory SHA-256 hashes remain untouched, and optionally runs test suites.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from awo.codemods.python_codemod import CodemodResult


def compute_tree_hashes(root_dir: str | Path) -> Dict[str, str]:
    """Compute SHA-256 hashes of every non-cache file under `root_dir`."""
    root = Path(root_dir).resolve()
    hashes: Dict[str, str] = {}
    if not root.exists():
        return hashes
    skip = {".git", ".venv", "__pycache__", "node_modules", ".pytest_cache"}
    for p in sorted(root.rglob("*")):
        if not p.is_file() or any(part in skip for part in p.parts):
            continue
        rel = str(p.relative_to(root)).replace("\\", "/")
        hashes[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashes


class SandboxTestResult(BaseModel):
    sandbox_dir: str
    applied_files: List[str] = Field(default_factory=list)
    syntax_all_valid: bool = True
    original_unchanged: bool = True
    command_executed: Optional[str] = None
    command_exit_code: Optional[int] = None
    command_passed: bool = True
    stdout_tail: str = ""
    stderr_tail: str = ""


class IsolatedCodeSandbox:
    """Applies verified codemods inside an isolated temp directory without mutating source files."""

    def run_in_sandbox(
        self,
        repo_dir: str | Path,
        codemods: List[CodemodResult],
        *,
        test_command: Optional[Sequence[str]] = None,
        timeout_seconds: float = 60.0,
    ) -> SandboxTestResult:
        orig_root = Path(repo_dir).resolve()
        pre_hashes = compute_tree_hashes(orig_root)

        with tempfile.TemporaryDirectory(prefix="awo_sandbox_") as tmp_dir:
            sb_root = Path(tmp_dir) / orig_root.name
            shutil.copytree(
                orig_root,
                sb_root,
                ignore=shutil.ignore_patterns(".git", ".venv", "__pycache__", "node_modules", ".pytest_cache"),
            )

            applied_files: List[str] = []
            syntax_ok = True
            for cm in codemods:
                if not cm.syntax_valid:
                    syntax_ok = False
                    continue
                if cm.modified:
                    tgt = (sb_root / cm.file_path).resolve()
                    tgt.parent.mkdir(parents=True, exist_ok=True)
                    tgt.write_text(cm.modified_source, encoding="utf-8")
                    applied_files.append(cm.file_path)

            exit_code: Optional[int] = None
            cmd_passed = True
            out_tail = ""
            err_tail = ""
            cmd_str: Optional[str] = None

            if test_command and syntax_ok:
                cmd = [sys.executable if c == "python" else str(c) for c in test_command]
                cmd_str = " ".join(cmd)
                try:
                    proc = subprocess.run(
                        cmd,
                        cwd=str(sb_root),
                        capture_output=True,
                        text=True,
                        timeout=timeout_seconds,
                    )
                    exit_code = proc.returncode
                    cmd_passed = proc.returncode == 0
                    out_tail = proc.stdout[-1500:]
                    err_tail = proc.stderr[-1500:]
                except subprocess.TimeoutExpired:
                    exit_code = -1
                    cmd_passed = False
                    err_tail = f"Sandbox test command timed out after {timeout_seconds}s."
            elif not syntax_ok:
                cmd_passed = False

            post_hashes = compute_tree_hashes(orig_root)
            unchanged = pre_hashes == post_hashes

            return SandboxTestResult(
                sandbox_dir=str(sb_root),
                applied_files=applied_files,
                syntax_all_valid=syntax_ok,
                original_unchanged=unchanged,
                command_executed=cmd_str,
                command_exit_code=exit_code,
                command_passed=cmd_passed and syntax_ok and unchanged,
                stdout_tail=out_tail,
                stderr_tail=err_tail,
            )
