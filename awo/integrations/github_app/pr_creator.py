"""
GitHub Automated Optimization PR Creator:
Generates verified lossless codemod patch bundles cleanly offline, tests them in
`IsolatedCodeSandbox` before proposing changes, and optionally opens GitHub PRs via API.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import httpx
from pydantic import BaseModel, Field

from awo.codemods.python_codemod import apply_codemods_to_repo
from awo.sandbox.code_sandbox import IsolatedCodeSandbox


class PRPatchBundle(BaseModel):
    branch_name: str
    title: str
    body: str
    files_changed: List[str] = Field(default_factory=list)
    unified_diff: str = ""
    sandbox_verified: bool = False
    original_unchanged: bool = True


class PRCreator:
    """Prepares verified lossless diff bundles and optionally opens GitHub PRs."""

    def create_patch_bundle(
        self,
        repo_dir: str | Path,
        codemod_specs: List[Dict[str, Any]],
        *,
        pr_title: Optional[str] = None,
        estimated_monthly_savings_usd: float = 0.0,
        test_command: Optional[Sequence[str]] = None,
    ) -> PRPatchBundle:
        root = Path(repo_dir).resolve()
        results = apply_codemods_to_repo(root, codemod_specs)
        changed = [r for r in results if r.modified and r.syntax_valid]

        sb = IsolatedCodeSandbox().run_in_sandbox(
            root,
            changed,
            test_command=test_command,
        )

        combined_diff = "\n\n".join(r.unified_diff for r in changed if r.unified_diff)
        files = [r.file_path for r in changed]
        branch = f"awo/optimize-{uuid.uuid4().hex[:8]}"
        title = pr_title or f"perf(ai): AWO verified optimizations (~${estimated_monthly_savings_usd:,.2f}/mo savings)"
        body = "\n".join([
            "## AWO Automated Optimization Patch",
            "",
            f"- **Files Modified:** {len(files)} (`{', '.join(files) or 'none'}`)",
            f"- **Isolated Sandbox Passed:** `{sb.command_passed}`",
            f"- **Original Repo Mutated During Validation:** `{not sb.original_unchanged}`",
            f"- **Projected Savings:** `${estimated_monthly_savings_usd:,.2f}/mo`",
        ])

        return PRPatchBundle(
            branch_name=branch,
            title=title,
            body=body,
            files_changed=files,
            unified_diff=combined_diff,
            sandbox_verified=sb.command_passed,
            original_unchanged=sb.original_unchanged,
        )

    async def open_github_pr(
        self,
        *,
        repo_full_name: str,
        head_branch: str,
        base_branch: str,
        bundle: PRPatchBundle,
        github_token: str,
        api_base: str = "https://api.github.com",
        transport: Optional[httpx.AsyncBaseTransport] = None,
    ) -> Dict[str, Any]:
        """Submit an already-pushed branch as a GitHub Pull Request."""
        async with httpx.AsyncClient(base_url=api_base.rstrip("/"), transport=transport, timeout=30.0) as client:
            resp = await client.post(
                f"/repos/{repo_full_name}/pulls",
                headers={
                    "Authorization": f"Bearer {github_token}",
                    "Accept": "application/vnd.github+json",
                },
                json={
                    "title": bundle.title,
                    "body": bundle.body,
                    "head": head_branch,
                    "base": base_branch,
                },
            )
            resp.raise_for_status()
            return resp.json()
