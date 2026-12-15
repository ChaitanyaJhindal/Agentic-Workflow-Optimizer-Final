"""
Engine 7 Context-Bloat & Control-Flow Forensics IR Models (Pydantic v2).
Framework-agnostic canonical contracts for TopologyFingerprint, 6-Bucket Attribution,
LCP Prefix Audit, Dead Context, Turn Decay, Retry Blast Radius, Branch Entropy,
Selective LLM Verdicts, Causal Pin Ledger, and Deep Context Audit Reports.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field


class TopologyFingerprint(BaseModel):
    is_multi_turn: bool = False
    has_tool_loops: bool = False
    has_retry_cycles: bool = False
    has_branching_router: bool = False
    has_code_guards: bool = False
    active_lenses: List[str] = Field(default_factory=lambda: ["lcp_prefix_audit", "dead_context_audit"])
    skipped_lenses: List[str] = Field(default_factory=list)
    signals: Dict[str, Any] = Field(default_factory=dict)


class PromptBucketBreakdown(BaseModel):
    node_id: str
    model_id: str = ""
    call_count: int = 0
    static_instructions: int = 0
    injected_schemas_or_tools: int = 0
    retrieved_rag_or_evidence: int = 0
    conversation_history: int = 0
    runtime_data_or_tool_outputs: int = 0
    retry_feedback: int = 0
    total_tokens: int = 0
    estimated_waste_tokens: int = 0
    waste_pct: float = 0.0


class PrefixCacheFinding(BaseModel):
    finding_id: str
    node_id: str
    call_count: int = 0
    lcp_tokens: int = 0
    lcp_bytes: int = 0
    static_mass_tokens: int = 0
    lcp_ratio: float = 0.0
    prefix_eligibility_score: float = 0.0
    first_divergence_byte: int = 0
    first_divergence_line: int = 1
    divergence_snippet: str = ""
    ast_culprit_location: str = ""
    ast_culprit_expr: str = ""
    non_deterministic_serialization: bool = False
    lcp_tokens_sorted: int = 0
    cache_control_wired: bool = False
    observed_cached_tokens_avg: float = 0.0
    recommended_split: str = ""
    estimated_tokens_cacheable: int = 0


class DeadContextFinding(BaseModel):
    finding_id: str
    block_id: str
    node_id: str
    bucket: str
    block_label: str
    tokens: int = 0
    utilization_ratio: float = 0.0
    output_variance_sensitivity: float = 0.0
    cache_break_even_passed: bool = True
    recommended_strategy: Literal[
        "static_strip",
        "cache_safe_suffix",
        "deferred_tool_loader",
        "compress_to_glossary",
    ] = "static_strip"
    overlapping_fields: List[str] = Field(default_factory=list)
    rationale: str = ""


class TurnDecayFinding(BaseModel):
    finding_id: str
    node_id: str
    session_count: int = 0
    max_turns_observed: int = 0
    tokens_per_turn_slope: float = 0.0
    structural_noise_ratio: float = 0.0
    dead_compactor_detected: bool = False
    compactor_details: Dict[str, Any] = Field(default_factory=dict)
    cross_turn_leaks: List[Dict[str, Any]] = Field(default_factory=list)
    preserves_error_signals: bool = True
    optimal_window_w: int = 2
    window_recall_at_w: float = 1.0
    window_curve: List[Dict[str, Any]] = Field(default_factory=list)
    recommended_action: str = ""
    estimated_tokens_saved_per_session: int = 0


class RetryBlastFinding(BaseModel):
    finding_id: str
    cycle_nodes: List[str] = Field(default_factory=list)
    failing_node_id: str
    back_edge_target: str
    replay_token_multiplier: float = 1.0
    cumulative_replay_tokens: int = 0
    idempotent_repeat_count: int = 0
    blind_validator_node: Optional[str] = None
    brittle_exhaustion_handler: Optional[str] = None
    recommended_back_edge_target: str = ""
    estimated_tokens_saved: int = 0


class BranchEntropyFinding(BaseModel):
    finding_id: str
    node_id: str
    section_id: str
    section_tokens: int = 0
    branch_utilization: Dict[str, float] = Field(default_factory=dict)
    zero_util_branches: List[str] = Field(default_factory=list)
    active_branches: List[str] = Field(default_factory=list)
    cache_break_even_passed: bool = True
    recommended_strategy: str = "branch_context_scoping"
    estimated_tokens_saved: int = 0


class CodeGuardRecord(BaseModel):
    guard_id: str
    node_id: str
    guard_kind: Literal[
        "pydantic_model",
        "pydantic_validator",
        "json_schema_response_format",
        "zod_schema",
        "try_except_sanitizer",
    ]
    source_file: str = ""
    line_number: int = 0
    enforced_fields: List[str] = Field(default_factory=list)
    enforced_literals: List[str] = Field(default_factory=list)
    summary: str = ""


class PromptRuleRecord(BaseModel):
    rule_id: str
    node_id: str
    source_file: str = ""
    sentence: str
    tokens: int = 0
    imperative_markers: List[str] = Field(default_factory=list)
    referenced_terms: List[str] = Field(default_factory=list)


class SemanticRuleVerdict(BaseModel):
    rule_id: str
    node_id: str
    verdict: Literal["REDUNDANT_WITH_CODE", "PARTIALLY_COVERED", "MUST_KEEP_IN_PROMPT"]
    matched_guard: str = ""
    compressed_replacement: str = ""
    estimated_tokens_saved: int = 0
    confidence: float = 0.75
    rationale: str = ""
    judged_by: str = "deterministic_fallback"


class SemanticDeadContextVerdict(BaseModel):
    block_id: str
    node_id: str
    verdict: Literal["SAFE_TO_STRIP", "COMPRESS_TO_GLOSSARY", "CAUSALLY_REQUIRED"]
    estimated_tokens_saved: int = 0
    confidence: float = 0.75
    rationale: str = ""
    judged_by: str = "deterministic_fallback"


class RemediationPrescription(BaseModel):
    prescription_id: str
    node_id: str
    category: str
    title: str
    action: str
    expected_tokens_saved: int = 0
    latency_impact_pct: float = 0.0
    safety_confidence: float = 0.85
    priority_score: float = 0.0
    cache_safe: bool = True
    gate_verified: Optional[bool] = None


class CausalPinEntry(BaseModel):
    block_id: str
    node_id: str
    reason: str
    reverted_candidate_id: str = ""
    decision_flips: int = 0


class ConvergencePassSummary(BaseModel):
    pass_index: int
    new_findings: int = 0
    incremental_tokens_saved: int = 0
    incremental_token_delta_pct: float = 0.0
    stopped_reason: str = ""


class DeepContextAuditReport(BaseModel):
    workflow_id: str
    total_prompt_tokens_analyzed: int = 0
    estimated_waste_tokens: int = 0
    waste_pct: float = 0.0
    prefix_cache_eligibility_score: float = 100.0
    fingerprint: TopologyFingerprint = Field(default_factory=TopologyFingerprint)
    bucket_table: List[PromptBucketBreakdown] = Field(default_factory=list)
    prefix_findings: List[PrefixCacheFinding] = Field(default_factory=list)
    dead_context_findings: List[DeadContextFinding] = Field(default_factory=list)
    turn_decay_findings: List[TurnDecayFinding] = Field(default_factory=list)
    retry_findings: List[RetryBlastFinding] = Field(default_factory=list)
    branch_findings: List[BranchEntropyFinding] = Field(default_factory=list)
    code_guards: List[CodeGuardRecord] = Field(default_factory=list)
    prompt_rules: List[PromptRuleRecord] = Field(default_factory=list)
    rule_verdicts: List[SemanticRuleVerdict] = Field(default_factory=list)
    dead_context_verdicts: List[SemanticDeadContextVerdict] = Field(default_factory=list)
    remediation_roadmap: List[RemediationPrescription] = Field(default_factory=list)
    causal_pin_ledger: List[CausalPinEntry] = Field(default_factory=list)
    convergence_passes: List[ConvergencePassSummary] = Field(default_factory=list)
    idempotent_remaining_findings: int = 0
    llm_reasoning_used: bool = False
    llm_cards_sent: int = 0
