"""
Canonical Pydantic v2 IR Contracts for AWO v2.1.1 Engine 5 (Arch 5):
Flag-Free, Mathematically Idempotent Agent Consolidation & Topology Fusion.
Zero network, LLM, or SQLite side effects.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class ConsolidationConfig(BaseModel):
    """Intrinsic safety, economic, and idempotency policy for chain fusion (1A/2A/3A)."""

    max_context_fraction: float = Field(default=0.60, gt=0.1, le=0.95)
    abs_context_token_cap: int = Field(default=16000, ge=512)
    max_unique_tools: int = Field(default=8, ge=1)
    max_external_output_fields: int = Field(default=16, ge=1)
    max_cognitive_objectives: int = Field(default=8, ge=1)
    latency_weight_usd_per_ms_1k: float = Field(default=0.00001, ge=0.0)
    overload_penalty_gamma: float = Field(default=0.0015, ge=0.0)
    tool_penalty_eta: float = Field(default=0.0005, ge=0.0)
    polish_with_llm: bool = False
    max_closure_rounds: int = Field(default=3, ge=1, le=5)
    use_jev_boundaries: bool = False


class FusionBarrier(BaseModel):
    """Hard structural, semantic, purity, or safety barrier blocking unsafe fusion."""

    node_id: Optional[str] = None
    edge: Optional[List[str]] = None
    barrier_kind: Literal[
        "branch_parallelism",
        "validation_gate",
        "side_effect_purity",
        "cycle_or_hitl",
        "non_llm_or_excluded",
        "role_interference",
    ]
    reason: str


class IntrinsicNodeLoad(BaseModel):
    """Merge-invariant workload summary derived strictly from intrinsic node structure."""

    node_id: str
    canonical_clauses: List[str] = Field(default_factory=list)
    static_prompt_tokens: int = 0
    dynamic_input_tokens: int = 0
    completion_tokens: int = 0
    unique_tools: List[str] = Field(default_factory=list)
    output_fields: List[str] = Field(default_factory=list)
    cognitive_objectives: List[str] = Field(default_factory=list)
    model_id: str = "openai/gpt-oss-120b"
    tier_rank: int = 2


class CompositePromptSpec(BaseModel):
    """Structured composite agent specification ready for sandbox execution & codemods."""

    merged_node_id: str
    source_node_ids: List[str] = Field(default_factory=list)
    target_model_id: str
    composite_system_prompt: str
    canonical_clauses: List[str] = Field(default_factory=list)
    required_input_fields: List[str] = Field(default_factory=list)
    required_output_fields: List[str] = Field(default_factory=list)
    unique_tools: List[str] = Field(default_factory=list)
    synthesized_via: Literal["deterministic_clause_union", "llm_polished_closure"] = (
        "deterministic_clause_union"
    )
    invariants_preserved: bool = True


class ChainSegmentSolution(BaseModel):
    """Exact optimal contiguous slice [i..j] chosen by the Bellman DP."""

    segment_nodes: List[str] = Field(default_factory=list)
    target_model_id: str
    deduped_prompt_tokens: int = 0
    effective_completion_tokens: int = 0
    context_budget: int = 16000
    unique_tool_count: int = 0
    external_output_count: int = 0
    cognitive_objective_count: int = 0
    split_cost_usd_1k: float = 0.0
    fused_cost_usd_1k: float = 0.0
    savings_usd_1k: float = 0.0
    estimated_latency_reduction_pct: float = 0.0
    estimated_token_reduction_pct: float = 0.0
    composite_prompt_spec: CompositePromptSpec


class ConsolidationPlan(BaseModel):
    """Complete audit & execution summary for Engine 5 Agent Consolidation."""

    workflow_id: str
    status: Literal["optimized", "already_optimal"]
    chains_analyzed: int = 0
    barriers: List[FusionBarrier] = Field(default_factory=list)
    segments: List[ChainSegmentSolution] = Field(default_factory=list)
    candidates_count: int = 0
    total_nodes_before: int = 0
    total_nodes_after: int = 0
    total_savings_usd_1k: float = 0.0
    closure_rounds_executed: int = 1
    idempotency_verified: bool = True
