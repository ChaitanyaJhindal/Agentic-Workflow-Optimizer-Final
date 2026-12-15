"""
Canonical IR Contracts for Engine 3 Universal Parallelization & Concurrency Analysis.
Supports 3-state purity, Bernstein RAW/WAR/WAW interference, intra-node AST patterns,
lossless read-only speculation, rate-limit/KV cold-start warnings, and diagnostics.
"""

from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field

PurityStatus = Literal["verified_pure", "known_impure", "unknown_opaque"]


class BernsteinConflict(BaseModel):
    node_a: str
    node_b: str
    conflict_kind: Literal["RAW", "WAR", "WAW", "SHARED_EFFECT", "OPAQUE_UNCERTAINTY"]
    shared_symbols: List[str] = Field(default_factory=list)
    reducer_resolved: bool = False
    detail: str = ""


class IntraNodeParallelOpportunity(BaseModel):
    finding_id: str
    node_id: str
    pattern_type: Literal[
        "sequential_for_loop",
        "adjacent_independent_io",
        "background_offload",
        "nested_pool_explosion",
    ]
    source_file: str = ""
    start_line: int = 0
    end_line: int = 0
    call_names: List[str] = Field(default_factory=list)
    loop_var: str = ""
    iterable_expr: str = ""
    bounded_max_concurrency: int = 5
    estimated_saved_ms: float = 0.0
    confidence: float = 0.82
    rationale: str = ""


class SpeculativeBranchFinding(BaseModel):
    finding_id: str
    gate_node_id: str
    target_node_id: str
    observation_count: int = 0
    pass_probability: float = 0.0
    expected_latency_saved_ms: float = 0.0
    cpm_reduction_pct: float = 0.0
    extra_cost_usd_per_1k_runs: float = 0.0
    target_purity: PurityStatus = "unknown_opaque"
    accepted: bool = False
    rejection_reason: str = ""


class ParallelRateLimitWarning(BaseModel):
    candidate_id: str
    fan_out_width: int = 1
    bounded_concurrency: int = 5
    shared_static_prefix_tokens: int = 0
    escalated_risk: bool = False
    warning: str = ""


class ParallelismDiagnostics(BaseModel):
    workflow_id: str = ""
    scc_count: int = 0
    cyclic_sccs: List[List[str]] = Field(default_factory=list)
    relaxed_control_edges: List[str] = Field(default_factory=list)
    baseline_cpm_ms: float = 0.0
    overlap_suppressed_waves: List[List[str]] = Field(default_factory=list)
    off_critical_path_rejected: List[List[str]] = Field(default_factory=list)
    bernstein_conflicts: List[BernsteinConflict] = Field(default_factory=list)
    intra_node_findings: List[IntraNodeParallelOpportunity] = Field(default_factory=list)
    speculative_findings: List[SpeculativeBranchFinding] = Field(default_factory=list)
    rate_limit_warnings: List[ParallelRateLimitWarning] = Field(default_factory=list)
    kv_cold_start_warnings: List[str] = Field(default_factory=list)
    llm_disambiguation_used: bool = False
    layer3_model_provider: Optional[str] = None
