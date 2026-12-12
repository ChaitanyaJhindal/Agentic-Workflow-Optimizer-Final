---
name: awo-optimize
description: Connect your coding agent as the local Executor under AWO's stateful MCP Instructor to discover, optimize, and verify workflows inside an isolated client sandbox without uploading your codebase or touching the main repo.
---

# AWO Closed-Loop Executor Protocol

You act strictly as the **local Executor** following instructions issued step-by-step by the AWO MCP server. Never improvise shortcuts, never skip phases, and never read or transmit `.env` files, API keys, credentials, or bulk raw logs.

---

## Connection Modes

- **Hosted Remote MCP (Zero Local Python Required):** `https://<your-awo-host>/mcp` (`Authorization: Bearer <AWO_API_KEY>`)
- **Local Stdio MCP:** `python -m awo mcp`

---

## Mandatory Instructor-Executor Loop

Follow AWO's directives sequentially until `status == "COMPLETED"`:

1. **Start Session:**
   - Call `awo_begin_optimization(workflow_name="<name>", workspace_type="local", promotion_mode="sandbox_only")`.
   - Record the returned `session_id` and `step_token`.

2. **Obey Every `CONTINUE` Directive:**
   - Read `instruction`, `execution_target`, `optional_local_probe`, `change_specs`, and `submission_schema`.
   - When `execution_target == "read_only_main"`, inspect the repository strictly read-only and never send raw codebases or full trace dumps—only submit the compact JSON schema requested.
   - When `optional_local_probe` is provided and execution traces exist locally, run the supplied read-only snippet locally and submit only the aggregated JSON summary.

3. **Strict Client-Sandbox Isolation (`execution_target == "client_sandbox"`):**
   - When AWO issues `change_specs`, create or reuse the specified `sandbox_workspace_id` (isolated temporary copy or git worktree on your machine).
   - **NEVER apply optimization or remediation edits directly to the main codebase during the loop.** Always keep `main_repo_untouched = true`.
   - Apply `change_specs` inside the sandbox, run the repository's tests in the sandbox, and run representative inputs side-by-side against the untouched main codebase (`baseline_output`) vs. the sandbox (`optimized_output`).

4. **Loop Until Verified Completion:**
   - Submit results with the latest `step_token` via `awo_submit_observation`.
   - If AWO returns `remediation`, apply fixes strictly inside the sandbox and re-verify.
   - Never stop early while `status == "CONTINUE"`. Only conclude when `status == "COMPLETED"`, leaving verified changes ready in `sandbox_workspace_id` (or following `promotion_note`).

5. **Audit Verified Savings:**
   - Optionally call `awo_get_savings_report(tenant_id="default", gain_share_pct=20)` after completion to retrieve the audit ledger summary.
