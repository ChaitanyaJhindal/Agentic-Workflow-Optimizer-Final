"""Research-grade optimization engines across 6 dimensions."""

from awo.optimizers.caching import analyze_caching_opportunities
from awo.optimizers.handoff import ArtifactStore, analyze_data_handoffs
from awo.optimizers.model_routing import analyze_model_routing, score_task_complexity
from awo.optimizers.orchestrator import OptimizationOrchestrator, detect_plan_conflicts, select_pareto_candidates
from awo.optimizers.parallelization import analyze_parallelization, analyze_parallelization_async
from awo.optimizers.prompt_opt import (
    analyze_prompt_optimization,
    build_openrouter_reflect_fn,
    compress_prompt_preserving_invariants,
    count_tokens,
)
from awo.optimizers.topology import analyze_topology

__all__ = [
    "ArtifactStore",
    "OptimizationOrchestrator",
    "analyze_caching_opportunities",
    "analyze_data_handoffs",
    "analyze_model_routing",
    "analyze_parallelization",
    "analyze_parallelization_async",
    "analyze_prompt_optimization",
    "analyze_topology",
    "build_openrouter_reflect_fn",
    "compress_prompt_preserving_invariants",
    "count_tokens",
    "detect_plan_conflicts",
    "score_task_complexity",
    "select_pareto_candidates",
]
