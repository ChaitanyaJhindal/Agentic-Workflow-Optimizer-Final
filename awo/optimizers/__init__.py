"""Research-grade optimization engines across 6 dimensions."""

from awo.optimizers.agent_prune import analyze_agent_prune
from awo.optimizers.caching import analyze_caching_opportunities, calibrate_vcache_threshold
from awo.optimizers.consolidation_combiner import materialize_consolidated_graph
from awo.optimizers.consolidation_dp import analyze_agent_consolidation, verify_consolidation_counterfactually
from awo.optimizers.consolidation_models import ConsolidationConfig, ConsolidationPlan
from awo.optimizers.context_window import compute_optimal_history_window
from awo.optimizers.handoff import ArtifactStore, analyze_data_handoffs
from awo.optimizers.handoff_jsonpath import project_payload_by_jsonpaths
from awo.optimizers.model_routing import analyze_model_routing, analyze_model_routing_async, score_task_complexity
from awo.optimizers.orchestrator import OptimizationOrchestrator, detect_plan_conflicts, select_pareto_candidates
from awo.optimizers.parallelization import analyze_parallelization, analyze_parallelization_async
from awo.optimizers.pass_manager import AWOPassManager
from awo.optimizers.pass_models import AppliedPassStep, CompiledBranchPlan, CompilerPipelineResult, WorkflowState
from awo.optimizers.prompt_eval import PromptReflectionLedger
from awo.optimizers.prompt_gepa import run_gepa_evolution, run_gepa_evolution_async
from awo.optimizers.prompt_invariants import preserves_semantic_invariants
from awo.optimizers.prompt_opt import (
    analyze_prompt_optimization,
    analyze_prompt_optimization_async,
    build_async_openrouter_reflect_fn,
    build_openrouter_reflect_fn,
    compress_prompt_preserving_invariants,
    count_tokens,
)
from awo.optimizers.topology import analyze_topology

__all__ = [
    "AWOPassManager",
    "AppliedPassStep",
    "ArtifactStore",
    "CompiledBranchPlan",
    "CompilerPipelineResult",
    "ConsolidationConfig",
    "ConsolidationPlan",
    "OptimizationOrchestrator",
    "PromptReflectionLedger",
    "WorkflowState",
    "analyze_agent_consolidation",
    "analyze_agent_prune",
    "analyze_caching_opportunities",
    "analyze_data_handoffs",
    "analyze_model_routing",
    "analyze_model_routing_async",
    "analyze_parallelization",
    "analyze_parallelization_async",
    "analyze_prompt_optimization",
    "analyze_prompt_optimization_async",
    "analyze_topology",
    "build_async_openrouter_reflect_fn",
    "build_openrouter_reflect_fn",
    "calibrate_vcache_threshold",
    "compress_prompt_preserving_invariants",
    "compute_optimal_history_window",
    "count_tokens",
    "detect_plan_conflicts",
    "materialize_consolidated_graph",
    "preserves_semantic_invariants",
    "project_payload_by_jsonpaths",
    "run_gepa_evolution",
    "run_gepa_evolution_async",
    "score_task_complexity",
    "select_pareto_candidates",
    "verify_consolidation_counterfactually",
]
