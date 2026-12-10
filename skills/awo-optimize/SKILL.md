---
name: awo-optimize
description: Attach AWO v2.1 to any AI coding agent (Antigravity, Cursor, Claude Code, Codex, Windsurf) to optimize any codebase, prompt bundle, or trace export with zero raw trace dumps, lossless diffs, live visual UI telemetry, and 4-tier equivalence gates.
---

# AWO v2.1 Universal Optimization Skill

Use this skill whenever asked to cut LLM token/API spend, eliminate rate limits, speed up sequential calls via safe parallelization, optimize prompts/handoffs, or verify behavioral equivalence on **any** codebase or telemetry export.

---

## Connection Modes

- **Hosted Remote MCP (Render / Cloud — Zero Local Python Required):** Connect your coding agent over HTTPS (`https://<your-awo-host>/mcp` + Bearer `AWO_API_KEY`) and pass file contents inline via `source_files_json` (`{"agent.py": "..."}`) on `awo_optimize_anything`, `awo_scan_repo`, `awo_query_traces`, or `awo_generate_codemod_diff`.
- **Local Stdio MCP (Private Machine):** Connect `python -m awo mcp` and pass local paths (`repo_path` / `target_path`).

---

## Bring-Your-Own-Coding-Agent Edit-Then-Verify Loop

Follow this exact 5-step loop when attached via Remote HTTPS MCP or local `awo mcp`:

1. **Drop / Inspect Summary-First (Zero Raw Trace Dumps):**
   - Call `awo_optimize_anything(target_path="<repo_or_zip_or_file>", traces_path="<optional_traces>")` (or `source_files_json='{"agent.py": "..."}'` when using Remote MCP) **or** run incremental progressive disclosure:
     - `awo_scan_repo(repo_path="<repo>", summary_only=True)` for compact graph IR.
     - `awo_query_traces(repo_path="<repo>", traces_path="<traces>", recipe="cost_pareto")` (recipes: `cost_pareto`, `latency_bottlenecks`, `handoff_bloat`, `error_clusters`, `cache_opportunities`, `retry_loops`) or pass `question="..."` to run sandboxed SQL/Python analytics without dumping raw trace payloads into context.

2. **Retrieve Lossless Unified Diffs:**
   - Review the candidates returned by `awo_optimize_anything` or `awo_propose_optimizations`.
   - Generate syntax-checked LibCST / TypeScript patches via `awo_generate_codemod_diff(repo_path="<repo>", codemod_specs_json="...")`.

3. **Apply Changes Using Your Host Coding Agent:**
   - Apply the generated diffs and any framework-specific wiring (e.g., async scatter-gather `asyncio.gather`, `cache_control`, or field pruning) directly in the repo, preserving comments and docstrings.
   - Run the target repository's own test suite and fix any integration issues cleanly.

4. **Mandatory 4-Tier Equivalence Verification:**
   - Before shipping, run `awo_verify_equivalence(workflow_id="<wf>", candidate_ids_json="[...]", samples_json="[...]")`.
   - Only approve changes when `passed == true` and **`tier1_decision_flips == 0`** (deterministic decision leaf parity, structural cosine >= threshold, diff-only judge).

5. **Audit Verified Savings:**
   - Call `awo_get_savings_report(tenant_id="default", gain_share_pct=20)` to fetch the tamper-evident SHA-256 hash-chained USD savings summary and invoice.

---

## Live Visual UI Monitoring

When running the AWO Workplace server (`http://127.0.0.1:8000`) + frontend (`http://127.0.0.1:5173`), open the **Enterprise AWO v2** tab:
- Every MCP tool invocation (`awo_scan_repo`, `awo_query_traces`, `awo_optimize_anything`, `awo_propose_optimizations`, `awo_generate_codemod_diff`, `awo_verify_equivalence`, `awo_get_savings_report`) automatically streams live into the UI via `/ws/enterprise`.

---

## CLI Quick Commands (v2.1)

```bash
# Universal drop-anything entrypoint (repo dir, .zip archive, single script, prompts, or raw traces)
awo drop ./any-repo --traces ./traces.jsonl --diff

# Indexed Data-Analyst trace recipes & natural-language Q&A (zero raw trace dumps)
awo query ./traces.jsonl --recipe cost_pareto
awo query ./traces.jsonl --question "Which step wastes the most tokens or fails?"

# 1-Line OpenAI-compatible Live Optimization Proxy (semantic cache + model routing + SHA-256 ledger)
awo proxy --host 127.0.0.1 --port 8100
# Target app sets: OPENAI_BASE_URL=http://127.0.0.1:8100/v1

# Run MCP server over stdio for external AI coding agents
awo mcp

# Inspect tamper-evident savings ledger & gain-share invoice
awo savings --tenant default --gain-share-pct 20
```

## Guardrails

- Never print, log, or commit raw API keys (`OPENROUTER_API_KEY`, `GROQ_API_KEY_*`).
- Never skip `tier1_decision_flips == 0` equivalence gating before recommending production rollout.
- Keep target-application runtime credentials completely isolated from AWO optimizer keys.
