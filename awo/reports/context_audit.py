"""
Universal 8-Section Deep Context-Bloat Audit Report Renderer (JSON + Markdown).
Produces deterministic, secret-scrubbed executive & technical breakdowns from `DeepContextAuditReport`.
"""

from __future__ import annotations

from typing import Any, Dict, List

from awo.config import scrub_secrets
from awo.ir.context_models import DeepContextAuditReport


def render_context_audit_markdown(report: DeepContextAuditReport) -> str:
    """Render the 8-section Universal Deep Context-Bloat Audit Report cleanly."""
    fp = report.fingerprint
    lines: List[str] = [
        f"# Deep Context-Bloat & Control-Flow Audit — `{report.workflow_id}`",
        "",
        "## 1. Executive Context-Budget Summary & Prefix-Cache Eligibility Score",
        f"- **Total Prompt Tokens Analyzed:** `{report.total_prompt_tokens_analyzed:,}`",
        f"- **Estimated Actionable Waste:** `{report.estimated_waste_tokens:,}` tokens (**{report.waste_pct:.1f}%**)",
        f"- **Prefix-Cache Eligibility Score:** **{report.prefix_cache_eligibility_score:.1f}%**",
        f"- **Fixed-Point Convergence:** `{len(report.convergence_passes)}` pass(es) | **Idempotent Remaining Bloat:** `{report.idempotent_remaining_findings}` finding(s)",
        f"- **Selective Layer B Reasoning:** `{'Active (' + str(report.llm_cards_sent) + ' compact card(s))' if report.llm_reasoning_used else 'Offline Deterministic Mode (0 LLM calls)'}`",
        "",
        "## 2. Detected `TopologyFingerprint`",
        f"- **Multi-Turn:** `{fp.is_multi_turn}` | **Tool Loops:** `{fp.has_tool_loops}` | **Retry Cycles:** `{fp.has_retry_cycles}` | **Branching Router:** `{fp.has_branching_router}` | **AST Code Guards:** `{fp.has_code_guards}`",
        f"- **Active Lenses:** {', '.join(f'`{l}`' for l in fp.active_lenses) or 'None'}",
        f"- **Skipped Lenses:** {', '.join(f'`{l}`' for l in fp.skipped_lenses) or 'None'}",
        "",
        "## 3. 6-Bucket Per-Node Token Attribution Table",
        "| Node | Model | Static | Schemas/Tools | RAG | History | Data/Tools Out | Retry | Total | Waste % |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for b in report.bucket_table:
        lines.append(
            f"| `{b.node_id}` | `{b.model_id or '-'}` | {b.static_instructions} | {b.injected_schemas_or_tools} | "
            f"{b.retrieved_rag_or_evidence} | {b.conversation_history} | {b.runtime_data_or_tool_outputs} | "
            f"{b.retry_feedback} | {b.total_tokens} | {b.waste_pct:.1f}% |"
        )
    if not report.bucket_table:
        lines.append("| _(none)_ | - | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0% |")

    lines.extend(["", "## 4. Prefix-Cache Breakpoint Map"])
    if report.prefix_findings:
        lines.append("| Node | AST Location | LCP / Static Mass (tok) | Non-Det JSON | Cache Control | Recommended Split |")
        lines.append("| :--- | :--- | ---: | :---: | :---: | :--- |")
        for pf in report.prefix_findings:
            lines.append(
                f"| `{pf.node_id}` | `{pf.ast_culprit_location or f'line {pf.first_divergence_line}'}` | "
                f"{pf.lcp_tokens} / {pf.static_mass_tokens} ({pf.lcp_ratio*100:.0f}%) | "
                f"{'YES' if pf.non_deterministic_serialization else 'no'} | "
                f"{'YES' if pf.cache_control_wired else 'NO'} | {pf.recommended_split} |"
            )
    else:
        lines.append("- No prefix-cache sabotage breakpoints detected.")

    lines.extend(["", "## 5. Multi-Turn Decay, Dead-Compactor & Cross-Turn Leakage Ledger"])
    if report.turn_decay_findings:
        for tf in report.turn_decay_findings:
            leak_note = f"{len(tf.cross_turn_leaks)} cross-turn entity leak(s)" if tf.cross_turn_leaks else "0 leaks"
            lines.append(
                f"- **`{tf.node_id}`**: `{tf.tokens_per_turn_slope:.0f}` tok/turn slope | "
                f"Noise Ratio `{tf.structural_noise_ratio*100:.1f}%` | Optimal Window `W*={tf.optimal_window_w}` (`{tf.window_recall_at_w*100:.0f}%` recall) | "
                f"Dead Compactor: `{tf.dead_compactor_detected}` | {leak_note} | Errors Preserved: `{tf.preserves_error_signals}` — *{tf.recommended_action}*"
            )
    else:
        lines.append("- Not applicable or zero multi-turn decay / cross-turn contamination detected.")

    lines.extend(["", "## 6. Retry Blast-Radius, Idempotent Repeats & Validator-Blindness Matrix"])
    if report.retry_findings:
        lines.append("| Failing Node | Back-Edge Target | Replay Multiplier | Idempotent Repeats | Blind Validator | Recommended Target |")
        lines.append("| :--- | :--- | ---: | ---: | :--- | :--- |")
        for rf in report.retry_findings:
            lines.append(
                f"| `{rf.failing_node_id}` | `{rf.back_edge_target}` | {rf.replay_token_multiplier:.2f}x ({rf.cumulative_replay_tokens} tok) | "
                f"{rf.idempotent_repeat_count} | `{rf.blind_validator_node or '-'}` | `{rf.recommended_back_edge_target}` |"
            )
    else:
        lines.append("- Zero cyclic retry blast-radius multipliers or idempotent retry loops detected.")

    lines.extend(["", "## 7. Safe-to-Delete Ledger (Dead Context, Branch Scoping, Code-vs-Prompt & Causal Pins)"])
    if report.dead_context_verdicts:
        for dv in report.dead_context_verdicts:
            lines.append(f"- **[{dv.verdict}]** `{dv.node_id}` / `{dv.block_id}` (-{dv.estimated_tokens_saved} tok, via `{dv.judged_by}`): {dv.rationale}")
    if report.rule_verdicts:
        for rv in report.rule_verdicts:
            lines.append(f"- **[{rv.verdict}]** `{rv.node_id}` / `{rv.rule_id}` (-{rv.estimated_tokens_saved} tok, via `{rv.judged_by}`): {rv.rationale}")
    if report.branch_findings:
        for bf in report.branch_findings:
            lines.append(f"- **[BRANCH SCOPE]** `{bf.node_id}` section `{bf.section_id}` (-{bf.estimated_tokens_saved} tok): 0% util in {bf.zero_util_branches}")
    if report.causal_pin_ledger:
        for pin in report.causal_pin_ledger:
            lines.append(f"- **[CAUSAL PIN]** `{pin.node_id}` / `{pin.block_id}` locked: {pin.reason}")
    if not (report.dead_context_verdicts or report.rule_verdicts or report.branch_findings or report.causal_pin_ledger):
        lines.append("- No dead blocks, code-duplicated prompt rules, or branch kitchen-sink sections flagged.")

    lines.extend(["", "## 8. Gate-Verified Action Roadmap (Ranked by Tokens Saved x Latency x Safety)"])
    if report.remediation_roadmap:
        lines.append("| Rank | Node | Category | Action | Est. Tok Saved | Cache Safe | Gate Status | Priority |")
        lines.append("| ---: | :--- | :--- | :--- | ---: | :---: | :---: | ---: |")
        for idx, p in enumerate(report.remediation_roadmap[:20], start=1):
            gs = "VERIFIED" if p.gate_verified is True else ("REVERTED" if p.gate_verified is False else "PENDING_SHADOW")
            lines.append(
                f"| {idx} | `{p.node_id}` | `{p.category}` | {p.action[:110]} | {p.expected_tokens_saved} | "
                f"{'YES' if p.cache_safe else 'SUFFIX'} | {gs} | {p.priority_score:.1f} |"
            )
    else:
        lines.append("- Workflow context budget is already optimal across all inspected dimensions.")

    return scrub_secrets("\n".join(lines))


def build_context_audit_bundle(report: DeepContextAuditReport) -> Dict[str, Any]:
    """Return both structured JSON dict and secret-scrubbed Markdown string."""
    return {
        "json": report.model_dump(),
        "markdown": render_context_audit_markdown(report),
    }
