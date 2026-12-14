"""
Pydantic v2 contracts for AWO's Stateful Black-Box Instructor <-> Coding-Agent Executor Loop.
Exposes strictly neutral observability and client-sandbox execution contracts with zero internal
optimization heuristics or scoring details.
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class LoopPhase(str, Enum):
    PHASE_1_DISCOVERY = "PHASE_1_DISCOVERY"
    PHASE_2_TELEMETRY = "PHASE_2_TELEMETRY"
    PHASE_2B_TARGETED_FETCH = "PHASE_2B_TARGETED_FETCH"
    PHASE_3_WAVE_APPLY = "PHASE_3_WAVE_APPLY"
    PHASE_3_REMEDIATE = "PHASE_3_REMEDIATE"
    PHASE_4_VERIFY = "PHASE_4_VERIFY"
    COMPLETED = "COMPLETED"
    ABORTED = "ABORTED"


class AgentToolObservation(BaseModel):
    name: str
    description: str = ""
    io_operations: List[
        Literal[
            "none",
            "read_only",
            "db_write",
            "file_write",
            "http_mutation",
            "external_side_effect",
            "unknown",
        ]
    ] = Field(default_factory=list)


class AgentDiscoveryObservation(BaseModel):
    node_id: str
    label: str = ""
    framework: str = "python"
    kind: Literal["llm_call", "agent", "tool", "deterministic", "router", "prompt_template"] = "llm_call"
    model_id: str = "openai/gpt-oss-120b"
    provider: str = "groq"
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    source_file: str = ""
    start_line: int = 0
    end_line: int = 0
    role_summary: str = ""
    makes_final_decision: bool = False
    system_prompt_prefix: str = ""
    system_prompt: Optional[str] = None
    user_prompt_template: str = ""
    dynamic_slot_names: List[str] = Field(default_factory=list)
    dependencies: List[str] = Field(default_factory=list)
    tools: List[AgentToolObservation] = Field(default_factory=list)
    input_fields: List[str] = Field(default_factory=list)
    output_fields: List[str] = Field(default_factory=list)
    context_forensics: Dict[str, Any] = Field(default_factory=dict)


class EdgeDiscoveryObservation(BaseModel):
    source_node: str
    target_node: str
    fields_consumed: List[str] = Field(default_factory=list)
    conditional: bool = False


class DiscoverySubmission(BaseModel):
    languages: List[str] = Field(default_factory=list)
    frameworks_detected: List[str] = Field(default_factory=list)
    source_files: List[str] = Field(default_factory=list)
    agents: List[AgentDiscoveryObservation] = Field(default_factory=list)
    edges: List[EdgeDiscoveryObservation] = Field(default_factory=list)


class FieldByteStatObservation(BaseModel):
    node_id: str
    field_name: str
    avg_bytes: float = 0.0
    max_bytes: int = 0
    avg_tokens: float = 0.0
    null_rate: float = 0.0
    nunique: int = 0
    sample_preview: str = ""


class NodeTelemetryObservation(BaseModel):
    node_id: str
    call_count: int = 0
    mean_latency_ms: float = 0.0
    p50_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_prompt_tokens: float = 0.0
    mean_completion_tokens: float = 0.0
    mean_cost_usd: float = 0.0
    cached_tokens_avg: float = 0.0
    error_count: int = 0
    unique_prompt_count: Optional[int] = None
    unique_output_count: Optional[int] = None
    observed_models: List[str] = Field(default_factory=list)
    context_forensics: Dict[str, Any] = Field(default_factory=dict)


class TelemetrySubmission(BaseModel):
    telemetry_source: Literal["aggregated_by_script", "manual_estimate", "no_traces_available"] = (
        "no_traces_available"
    )
    trace_count: int = 0
    successful_traces: int = 0
    mean_latency_ms: float = 0.0
    p95_latency_ms: float = 0.0
    mean_tokens: float = 0.0
    mean_cost_usd: float = 0.0
    nodes: List[NodeTelemetryObservation] = Field(default_factory=list)
    field_stats: List[FieldByteStatObservation] = Field(default_factory=list)
    context_forensics: Dict[str, Any] = Field(default_factory=dict)


class TargetedNodeDetail(BaseModel):
    node_id: str
    system_prompt: Optional[str] = None
    user_prompt_template: Optional[str] = None
    output_schema_fields: List[str] = Field(default_factory=list)
    additional_input_fields: List[str] = Field(default_factory=list)
    additional_output_fields: List[str] = Field(default_factory=list)


class TargetedDetailsSubmission(BaseModel):
    nodes: List[TargetedNodeDetail] = Field(default_factory=list)
    extra_edges: List[EdgeDiscoveryObservation] = Field(default_factory=list)


class SandboxSampleObservation(BaseModel):
    sample_id: str
    node_id: str = "workflow"
    baseline_output: Any = None
    optimized_output: Any = None
    baseline_latency_ms: float = 0.0
    optimized_latency_ms: float = 0.0
    baseline_tokens: int = 0
    optimized_tokens: int = 0
    baseline_cost_usd: float = 0.0
    optimized_cost_usd: float = 0.0
    error: Optional[str] = None


class ExecutionVerificationSubmission(BaseModel):
    wave_index: int = 0
    sandbox_workspace_id: str
    main_repo_untouched: bool = True
    tests_passed: bool = True
    test_command: str = ""
    failure_summary: str = ""
    applied_change_ids: List[str] = Field(default_factory=list)
    sandbox_diff_summary: List[Dict[str, Any]] = Field(default_factory=list)
    samples: List[SandboxSampleObservation] = Field(default_factory=list)


class DirectiveEnvelope(BaseModel):
    model_config = ConfigDict(use_enum_values=True)
    session_id: str
    step_token: str
    phase: LoopPhase
    status: Literal["CONTINUE", "COMPLETED", "ABORTED"]
    execution_target: Literal["read_only_main", "client_sandbox", "none"]
    sandbox_workspace_id: str = ""
    promotion_mode: Literal["sandbox_only", "promote_after_gate"] = "sandbox_only"
    instruction: str
    next_tool: str = "awo_submit_observation"
    required_fields: List[str] = Field(default_factory=list)
    submission_schema: Dict[str, Any] = Field(default_factory=dict)
    targeted_node_ids: List[str] = Field(default_factory=list)
    optional_local_probe: Optional[Dict[str, str]] = None
    change_specs: List[Dict[str, Any]] = Field(default_factory=list)
    remediation: Optional[Dict[str, Any]] = None
    summary: Optional[Dict[str, Any]] = None
    wave_index: Optional[int] = None
