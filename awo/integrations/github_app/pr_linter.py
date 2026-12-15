"""
GitHub PR Linter:
Scans repositories or changed files for LLM anti-patterns (unrouted expensive models,
volatile KV prefixes, unparallelized pure calls, bloated handoffs) and generates a
quantified USD/month GitHub review comment.
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from pydantic import BaseModel, Field

from awo.ingestion.code_analyzer import PolyglotCodeAnalyzer
from awo.ingestion.correlator import correlate_static_and_runtime
from awo.ir.models import ExecutionTrace, OptimizationPlan, WorkflowGraph, WorkflowStats
from awo.optimizers.orchestrator import OptimizationOrchestrator


class PRLintReport(BaseModel):
    workflow_id: str
    nodes_scanned: int
    frameworks_detected: List[str] = Field(default_factory=list)
    estimated_monthly_savings_usd: float = 0.0
    plan: OptimizationPlan
    graph: Optional[WorkflowGraph] = None
    stats: Optional[WorkflowStats] = None
    markdown_comment: str = ""


class PRLinter:
    """Produces actionable Markdown PR comments backed by AWO static+runtime optimizers."""

    def lint_repo(
        self,
        repo_dir: str | Path,
        *,
        workflow_id: Optional[str] = None,
        traces: Optional[List[ExecutionTrace]] = None,
        provider: str = "groq",
        monthly_run_volume: int = 100_000,
    ) -> PRLintReport:
        graph = PolyglotCodeAnalyzer().analyze_path(repo_dir, workflow_id=workflow_id)
        stats = correlate_static_and_runtime(graph, list(traces or []))
        plan = OptimizationOrchestrator().build_plan(
            graph,
            stats,
            list(traces or []),
            provider=provider,
            monthly_run_volume=monthly_run_volume,
        )

        lines = [
            f"### AWO Cost & Latency Optimization Audit (`{graph.workflow_id}`)",
            "",
            f"- **Nodes Scanned:** `{len(graph.nodes)}` | **Frameworks:** `{', '.join(graph.frameworks_detected) or 'python'}`",
            f"- **Optimization Candidates Found:** `{len(plan.candidates)}` ({len(plan.pareto_candidate_ids)} Pareto-optimal)",
            f"- **Estimated Monthly Savings ({monthly_run_volume:,} runs/mo):** **${plan.estimated_total_monthly_savings_usd:,.2f}/mo**",
            "",
        ]
        if plan.candidates:
            lines.extend([
                "| Dimension | Target Node(s) | Improvement | Est. $/1k Runs | Risk |",
                "| :--- | :--- | :--- | ---: | :--- |",
            ])
            for c in plan.candidates[:10]:
                imp = []
                if c.estimated_cost_reduction_pct > 0:
                    imp.append(f"-{c.estimated_cost_reduction_pct:.1f}% cost")
                if c.estimated_latency_reduction_pct > 0:
                    imp.append(f"-{c.estimated_latency_reduction_pct:.1f}% lat")
                if c.estimated_token_reduction_pct > 0:
                    imp.append(f"-{c.estimated_token_reduction_pct:.1f}% tok")
                cost_cell = (
                    f"+${abs(c.estimated_savings_usd_per_1k_runs):.4f} *(latency trade-off)*"
                    if c.estimated_savings_usd_per_1k_runs < 0
                    else f"${c.estimated_savings_usd_per_1k_runs:.4f}"
                )
                lines.append(
                    f"| `{c.dimension}` | `{', '.join(c.target_nodes)}` | {', '.join(imp) or '-'} | "
                    f"{cost_cell} | `{c.risk_level}` |"
                )
        else:
            lines.append("No high-confidence optimization anti-patterns detected in this PR.")

        return PRLintReport(
            workflow_id=graph.workflow_id,
            nodes_scanned=len(graph.nodes),
            frameworks_detected=graph.frameworks_detected,
            estimated_monthly_savings_usd=plan.estimated_total_monthly_savings_usd,
            plan=plan,
            graph=graph,
            stats=stats,
            markdown_comment="\n".join(lines),
        )
