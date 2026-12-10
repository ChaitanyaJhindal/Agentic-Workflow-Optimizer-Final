"""4-Tier Statistical Verification Gate, Swap-Consistent LLM Judge, Paired Bootstrap CIs & Pareto Frontier."""

from awo.evaluation.gate import (
    GateThresholds,
    VerificationGate,
    build_openrouter_judge_callable,
    compute_tier1_equivalence,
    compute_tier2_cosine,
    evaluate_swap_consistent_pair,
    paired_bootstrap_ci,
    select_pareto_verified_configs,
)

__all__ = [
    "GateThresholds",
    "VerificationGate",
    "build_openrouter_judge_callable",
    "compute_tier1_equivalence",
    "compute_tier2_cosine",
    "evaluate_swap_consistent_pair",
    "paired_bootstrap_ci",
    "select_pareto_verified_configs",
]
