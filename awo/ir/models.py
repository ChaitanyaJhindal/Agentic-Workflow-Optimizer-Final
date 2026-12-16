"""
Canonical Framework-Neutral WorkflowIR (Pydantic v2).
Represents multi-agent / LLM workflows independent of OpenAI, Anthropic, Groq,
OpenRouter, LangGraph, CrewAI, PydanticAI, or Vercel AI SDK.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class ModelConfig(BaseModel):
    provider: str = "groq"
    model_id: str = "openai/gpt-oss-120b"
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    base_url_configured: Optional[str] = None


class ToolSpec(BaseModel):
    name: str
    description: str = ""
    is_pure: bool = True
    side_effects: List[str] = Field(default_factory=list)


class PromptTemplate(BaseModel):
    system_prompt: str = ""
    user_prompt_template: str = ""
    static_prefix_chars: int = 0
    dynamic_slot_names: List[str] = Field(default_factory=list)
    estimated_prompt_tokens: int = 0
    role: Optional[str] = None
    goal: Optional[str] = None
    backstory: Optional[str] = None
    output_schema_fields: List[str] = Field(default_factory=list)


class AgentNode(BaseModel):
    node_id: str
    label: str
    framework: str = "python"
    kind: Literal["llm_call", "agent", "tool", "deterministic", "router", "prompt_template"] = "llm_call"
    model: ModelConfig = Field(default_factory=ModelConfig)
    prompt: PromptTemplate = Field(default_factory=PromptTemplate)
    tools: List[ToolSpec] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    input_fields: List[str] = Field(default_factory=list)
    output_fields: List[str] = Field(default_factory=list)
    source_file: str = ""
    start_line: int = 0
    end_line: int = 0
    call_site_id: str = ""
    pure_computation: bool = True
    purity_status: Optional[Literal["verified_pure", "known_impure", "unknown_opaque"]] = None
    write_fields: List[str] = Field(default_factory=list)
    state_reducers: Dict[str, str] = Field(default_factory=dict)
    is_validation_gate: bool = False
    metadata: Dict[str, Any] = Field(default_factory=dict)


class DataEdge(BaseModel):
    source_node: str
    target_node: str
    fields_passed: List[str] = Field(default_factory=list)
    fields_consumed: List[str] = Field(default_factory=list)
    edge_kind: Literal["data_flow", "control_flow", "parallel_branch", "observed_execution_order"] = "data_flow"
    conditional: bool = False
    condition_expr: Optional[str] = None


class WorkflowGraph(BaseModel):
    workflow_id: str
    name: str
    root_dir: str = ""
    languages: List[str] = Field(default_factory=list)
    frameworks_detected: List[str] = Field(default_factory=list)
    nodes: List[AgentNode] = Field(default_factory=list)
    edges: List[DataEdge] = Field(default_factory=list)
    entry_nodes: List[str] = Field(default_factory=list)
    source_files: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)

    def node_map(self) -> Dict[str, AgentNode]:
        return {n.node_id: n for n in self.nodes}


class SpanRecord(BaseModel):
    span_id: str
    parent_span_id: Optional[str] = None
    node_id: str
    name: str = ""
    model_id: Optional[str] = None
    provider: Optional[str] = None
    start_time_ns: int = 0
    end_time_ns: int = 0
    latency_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    input_payload: Any = None
    output_payload: Any = None
    prompt_text: str = ""
    status: str = "ok"
    error: Optional[str] = None
    messages: List[Dict[str, Any]] = Field(default_factory=list)
    tool_schemas: List[Dict[str, Any]] = Field(default_factory=list)
    tool_calls: List[Dict[str, Any]] = Field(default_factory=list)
    session_id: Optional[str] = None
    turn_index: Optional[int] = None
    attempt_index: int = 0
    branch_label: Optional[str] = None
    cache_control_wired: Optional[bool] = None


class ExecutionTrace(BaseModel):
    trace_id: str
    workflow_id: str
    source_format: Literal["otel_gen_ai", "awo_proxy", "legacy_target_mas", "shadow", "generic"] = "legacy_target_mas"
    timestamp: str = ""
    status: str = "SUCCESS"
    total_latency_ms: float = 0.0
    total_tokens: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    spans: List[SpanRecord] = Field(default_factory=list)
    input_record: Dict[str, Any] = Field(default_factory=dict)
    final_output: Any = None
    session_id: Optional[str] = None
    turn_index: Optional[int] = None
    branch_label: Optional[str] = None


class NodeTelemetryStats(BaseModel):
    node_id: str
    call_count: int = 0
    mean_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_prompt_tokens: float = 0.0
    mean_completion_tokens: float = 0.0
    mean_total_tokens: float = 0.0
    mean_cost_usd: float = 0.0
    cost_share_pct: float = 0.0
    prefix_cacheable_ratio: float = 0.0
    output_determinism_score: float = 0.0
    observed_models: List[str] = Field(default_factory=list)


class WorkflowStats(BaseModel):
    workflow_id: str
    trace_count: int = 0
    successful_traces: int = 0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_tokens: float = 0.0
    mean_cost_usd: float = 0.0
    critical_path_nodes: List[str] = Field(default_factory=list)
    critical_path_latency_ms: float = 0.0
    prefix_cacheable_ratio: float = 0.0
    node_stats: Dict[str, NodeTelemetryStats] = Field(default_factory=dict)


class OptimizationCandidate(BaseModel):
    candidate_id: str
    dimension: Literal[
        "caching",
        "model_routing",
        "parallelization",
        "prompt_optimization",
        "topology",
        "data_handoff",
        "context_bloat",
    ]
    title: str
    description: str
    target_nodes: List[str] = Field(default_factory=list)
    estimated_latency_reduction_pct: float = 0.0
    estimated_token_reduction_pct: float = 0.0
    estimated_cost_reduction_pct: float = 0.0
    estimated_savings_usd_per_1k_runs: float = 0.0
    confidence: float = 0.75
    risk_level: Literal["low", "medium", "high"] = "low"
    requires_shadow_validation: bool = False
    codemod_specs: List[Dict[str, Any]] = Field(default_factory=list)
    evidence: Dict[str, Any] = Field(default_factory=dict)
    conflicts_with: List[str] = Field(default_factory=list)


class OptimizationPlan(BaseModel):
    plan_id: str
    workflow_id: str
    created_at: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    provider_mode: str = "groq"
    baseline_stats: Optional[WorkflowStats] = None
    candidates: List[OptimizationCandidate] = Field(default_factory=list)
    pareto_candidate_ids: List[str] = Field(default_factory=list)
    conflicts: List[Dict[str, Any]] = Field(default_factory=list)
    estimated_total_monthly_savings_usd: float = 0.0
    context_audit: Optional[Dict[str, Any]] = None
    parallel_diagnostics: Optional[Dict[str, Any]] = None
    routing_audit: Optional[Dict[str, Any]] = None
    consolidation_plan: Optional[Dict[str, Any]] = None
    compiled_branches: List[Dict[str, Any]] = Field(default_factory=list)
    pass_lineage: List[Dict[str, Any]] = Field(default_factory=list)
    selected_branch_id: str = "balanced"
    summary: Dict[str, Any] = Field(default_factory=dict)


class VerificationReport(BaseModel):
    workflow_id: str
    candidate_ids: List[str] = Field(default_factory=list)
    passed: bool = False
    sample_count: int = 0
    tier0_syntax_schema_pass_rate: float = 0.0
    tier1_structural_decision_score: float = 0.0
    tier1_decision_flips: int = 0
    tier2_semantic_cosine: float = 0.0
    tier3_swap_judge_score: Optional[float] = None
    latency_delta_pct: float = 0.0
    latency_ci95: List[float] = Field(default_factory=lambda: [0.0, 0.0])
    cost_delta_pct: float = 0.0
    cost_ci95: List[float] = Field(default_factory=lambda: [0.0, 0.0])
    token_delta_pct: float = 0.0
    tier0_pass_ci95_low: float = 0.0
    decision_flip_rate_ci95_high: float = 1.0
    clustered_bootstrap_used: bool = False
    cluster_count: int = 0
    pareto_optimal: bool = False
    failures: List[str] = Field(default_factory=list)
