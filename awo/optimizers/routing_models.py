"""
Canonical Pydantic v2 IR Contracts for AWO v2.1.1 Engine 2 (Arch 5):
Universal, Research-Backed, Deterministic Model Routing & Cascade Engine.
Zero network or SQLite I/O; safe to import across providers, optimizers, gateway & MCP.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class CatalogModelSpec(BaseModel):
    """Normalized, telemetry-quantized model entry from live OpenRouter `/models` + `/endpoints`."""

    model_id: str
    canonical_slug: str
    provider: str = "openrouter"
    context_length: int = 8192
    max_completion_tokens: Optional[int] = None
    prompt_price_per_token_usd: float = 0.0
    completion_price_per_token_usd: float = 0.0
    cache_read_price_per_token_usd: Optional[float] = None
    input_modalities: List[str] = Field(default_factory=lambda: ["text"])
    output_modalities: List[str] = Field(default_factory=lambda: ["text"])
    supported_parameters: List[str] = Field(default_factory=list)
    expiration_date: Optional[str] = None
    zdr_supported: bool = False
    endpoint_status: Literal["up", "degraded", "down", "unknown"] = "unknown"
    uptime_pct_q: Optional[int] = None
    p50_latency_ms_q: Optional[int] = None
    p90_latency_ms_q: Optional[int] = None
    p50_tps_q: Optional[int] = None
    telemetry_available: bool = False
    legacy_tier: Optional[Literal["light", "medium", "heavy"]] = None


class CatalogSnapshot(BaseModel):
    """Immutable, content-hashed catalog snapshot for deterministic model routing."""

    provider: str = "openrouter"
    fetched_at_epoch: int = 0
    ttl_seconds: int = 86400
    catalog_hash: str = ""
    stale_fallback: bool = False
    models: List[CatalogModelSpec] = Field(default_factory=list)


class RoutingPolicyConfig(BaseModel):
    """Locked optimization objective, statistical budget, and hysteresis pinning policy."""

    objective: Literal["cost_first", "balanced_pareto", "latency_first"] = "cost_first"
    top_k: int = Field(default=5, ge=2, le=10)
    sample_count: int = Field(default=15, ge=1, le=50)
    budget_per_node_usd: float = Field(default=0.15, ge=0.01)
    hysteresis_margin: float = Field(default=0.15, ge=0.0, le=0.5)
    latency_ceiling_ratio: float = Field(default=1.15, ge=1.0)
    min_uptime_pct: int = Field(default=95, ge=0, le=100)
    deprecation_buffer_days: int = Field(default=14, ge=0)
    require_zdr: bool = False
    enable_cascade: bool = True
    enable_jev_profiler: bool = True
    catalog_ttl_seconds: int = Field(default=86400, ge=60)


class NodeRoutingProfile(BaseModel):
    """DAG-aware workload & capability requirements profile for a single workflow node."""

    node_id: str
    node_fingerprint_hash: str
    current_model_id: str
    raw_prompt_tokens: int
    effective_prompt_tokens: int
    mean_completion_tokens: int
    cache_read_ratio: float = 0.0
    requires_tools: bool = False
    requires_structured_output: bool = False
    requires_reasoning: bool = False
    required_input_modalities: List[str] = Field(default_factory=lambda: ["text"])
    required_context_tokens: int = 4096
    required_max_output_tokens: int = 512
    dag_fan_in: int = 0
    dag_fan_out: int = 0
    in_retry_cycle: bool = False
    is_validation_gate: bool = False
    complexity_band: Literal["low", "medium", "high"] = "medium"
    complexity_score: float = 0.5
    complexity_source: Literal["jev", "deterministic"] = "deterministic"
    signals: List[str] = Field(default_factory=list)


class ShortlistEntry(BaseModel):
    """Pareto-curated tournament finalist slot."""

    spec: CatalogModelSpec
    band_role: Literal[
        "cheapest_viable",
        "budget_balanced",
        "mid_tier",
        "speed_leader",
        "baseline",
        "pareto_fill",
    ]
    pareto_layer: int = 0
    projected_cost_per_1k_usd_q: float = 0.0
    projected_p50_ms_q: int = 999900


class CascadePolicySpec(BaseModel):
    """Closed-form 1-hop Cascade Routing policy derived from empirical tournament outcomes."""

    enabled: bool = False
    fast_model_slug: str = ""
    fast_model_id: str = ""
    escalate_model_slug: str = ""
    escalate_model_id: str = ""
    measured_escalation_rate: float = 0.0
    triggers: List[str] = Field(
        default_factory=lambda: ["empty_output", "schema_parse_error", "tool_call_invalid"]
    )
    expected_cost_per_1k_usd: float = 0.0
    expected_p90_ms: float = 0.0


class TournamentTrialResult(BaseModel):
    """4-Tier Behavioral Equivalence & Paired Bootstrap trial outcome for one finalist."""

    canonical_slug: str
    model_id: str
    sample_count: int = 0
    tier0_pass_rate: float = 0.0
    tier1_decision_flips: int = 0
    tier1_score: float = 0.0
    tier2_cosine: float = 0.0
    measured_cost_per_1k_usd: float = 0.0
    cost_delta_pct: float = 0.0
    cost_ci95: List[float] = Field(default_factory=lambda: [0.0, 0.0])
    measured_p50_ms: float = 0.0
    measured_p90_ms: float = 0.0
    latency_delta_pct: float = 0.0
    latency_ci95: List[float] = Field(default_factory=lambda: [0.0, 0.0])
    trial_spend_usd: float = 0.0
    gate_passed: bool = False
    rejection_reason: Optional[str] = None
    budget_capped: bool = False
    failed_sample_indices: List[int] = Field(default_factory=list)


class RoutingPinRecord(BaseModel):
    """Persisted content-addressed SQLite hysteresis pin for zero-churn reproducibility."""

    workflow_hash: str
    node_id: str
    policy_hash: str
    pinned_canonical_slug: str
    pinned_model_id: str
    fallback_slugs: List[str] = Field(default_factory=list)
    cascade_policy: Optional[CascadePolicySpec] = None
    catalog_hash: str
    pinned_cost_per_1k_usd: float
    pinned_p90_ms: float = 0.0
    verified_samples: int = 0
    verified_decision_flips: int = 0
    pin_action: Literal[
        "created",
        "held",
        "switched_margin",
        "evicted_deprecated",
        "evicted_constraint",
        "evicted_regression",
    ]
    updated_at: float = 0.0


class NodeRoutingDecision(BaseModel):
    """Final routing decision + audit trail for a single workflow node."""

    node_id: str
    from_model: str
    selected_canonical_slug: str
    selected_model_id: str
    strategy: Literal["direct_route", "cascade_route", "keep_baseline", "shortlist_unverified"]
    pin_action: str
    catalog_hash: str
    policy_hash: str
    baseline_cost_per_1k_usd: float = 0.0
    projected_cost_per_1k_usd: float = 0.0
    cost_reduction_pct: float = 0.0
    latency_reduction_pct: float = 0.0
    shortlist: List[ShortlistEntry] = Field(default_factory=list)
    trials: List[TournamentTrialResult] = Field(default_factory=list)
    cascade_policy: Optional[CascadePolicySpec] = None
    fallback_chain: List[str] = Field(default_factory=list)
    openrouter_suffix: Literal["", ":nitro", ":floor"] = ""
    total_tournament_spend_usd: float = 0.0
    reason: str = ""


class RoutingAuditReport(BaseModel):
    """Complete workflow-level Arch 5 routing & cascade audit summary."""

    workflow_id: str
    provider: str
    catalog_hash: str
    policy_hash: str
    catalog_model_count: int = 0
    eligible_model_count: int = 0
    total_tournament_spend_usd: float = 0.0
    decisions: List[NodeRoutingDecision] = Field(default_factory=list)
    summary: Dict[str, Any] = Field(default_factory=dict)
