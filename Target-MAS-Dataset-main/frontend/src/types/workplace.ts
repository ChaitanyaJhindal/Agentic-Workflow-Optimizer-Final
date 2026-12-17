export type NavTab = 'enterprise' | 'office' | 'results';

export type OptimizationDimension =
  | 'communication_data_handoff'
  | 'workflow_parallelization'
  | 'model_selection'
  | 'agent_consolidation'
  | 'prompt_optimization'
  | 'caching'
  | 'context_bloat';

export type AgentVisualState =
  | 'idle'
  | 'thinking'
  | 'working'
  | 'waiting'
  | 'moving'
  | 'parallel_working'
  | 'completed'
  | 'failed'
  | 'blocked';

export interface WorkflowSummary {
  workflow_id: string;
  workflow_name: string;
  session_id?: string;
  raw_workflow_id?: string;
  source?: string;
  updated_at?: number;
  estimated_monthly_savings_usd?: number;
  candidate_count?: number;
  frameworks_detected?: string[];
  languages?: string[];
  agent_count: number;
  baseline_model: string;
  llm_provider: string;
  has_historical_traces: boolean;
  historical_trace_count: number;
  telemetry_mode?: 'measured' | 'static_estimate';
  verification_status?: 'passed' | 'failed' | 'pending';
  decision_flips?: number;
  verification_sample_count?: number;
  estimated_cost_reduction_pct?: number;
  estimated_token_reduction_pct?: number;
  estimated_latency_reduction_pct?: number;
  has_approved_scope: boolean;
  approved_candidate_count: number;
  has_discovery_report: boolean;
}

export interface AgentProfile {
  agent_id: string;
  agent_name: string;
  role: string;
  goal?: string;
  responsibilities: string[];
  source_file?: string | null;
  start_line?: number | null;
  dependencies: string[];
  input_fields: string[];
  output_fields: string[];
  model: string;
  original_prompt_preview?: string;
  execution_style?: 'pure_llm' | 'hybrid_python_plus_llm';
  helper_functions?: string[];
  historical_mean_latency_seconds?: number | null;
  historical_mean_tokens?: number | null;
  historical_mean_cost_usd?: number | null;
}

export interface WorkflowOverviewResponse {
  workflow_id: string;
  workflow_name: string;
  baseline_model: string;
  llm_provider: string;
  agents: AgentProfile[];
  execution_order: string[];
  historical_baseline: {
    fixed_baseline_reference_id?: string | null;
    source: string;
    re_executed: boolean;
    groq_api_calls: number;
    matched_input_count: number;
    total_historical_traces_found?: number;
    metrics: Record<string, any>;
    trace_directory?: string | null;
    excluded_records?: any[];
  };
  approved_scope?: Record<string, any> | null;
  approved_candidates: Record<string, any>[];
  discovered_candidates_by_dimension: Record<string, Record<string, any>[]>;
}

export interface ReviewCandidate {
  candidate_id: string;
  dimension: OptimizationDimension | string;
  dimension_label: string;
  title: string;
  tier: string;
  target_agents: string[];
  observed_problem?: string;
  proposed_solution?: string;
  requires_validation: boolean;
  requires_risk_acknowledgement: boolean;
  risk_level?: string;
  risk_warning?: string;
  eligible: boolean;
  already_approved: boolean;
}

export interface WorkflowReviewResponse {
  workflow_id: string;
  has_discovery_report: boolean;
  has_approved_scope: boolean;
  approved_candidate_ids: string[];
  summary: Record<string, any>;
  dimension_counts: Record<string, any>[];
  candidates: ReviewCandidate[];
}

export interface ApproveScopeRequest {
  selected_candidate_ids: string[];
  risk_acknowledged_candidate_ids: string[];
}

export interface BaselineResponse {
  workflow_id: string;
  fixed_baseline_reference_id?: string | null;
  source: string;
  execution_mode: string;
  re_executed: boolean;
  groq_api_calls: number;
  trace_directory?: string | null;
  total_historical_traces_found: number;
  matched_input_count: number;
  unmatched_input_count: number;
  excluded_records: any[];
  execution_order: string[];
  historical_model: string;
  metrics: Record<string, any>;
  traces: Record<string, any>[];
  replay_traces?: Record<string, any>[];
}

export interface ExperimentStartRequest {
  workflow_id: string;
  experiment_type: 'two_phase_study' | 'dimension_ablation_suite' | 'combined_single_workflow';
  selected_dimensions?: OptimizationDimension[];
  num_runs: number;
  approved_scope_reference?: string | null;
  evaluation_mode?: 'equivalence' | 'ragas';
  enable_equivalence_llm_judge?: boolean;
  equivalence_criteria?: {
    min_structural_decision_score?: number;
    min_semantic_cosine?: number;
    min_llm_judge_score?: number;
    max_decision_flips?: number;
    max_regression_vs_foundation?: number;
  };
  quality_criteria?: {
    min_faithfulness?: number;
    min_context_precision?: number;
    min_context_recall?: number;
    max_regression_vs_foundation?: number;
    require_all_metrics_available?: boolean;
    max_faithfulness_drop?: number;
    max_context_precision_drop?: number;
    max_context_recall_drop?: number;
    min_absolute_faithfulness?: number;
    min_absolute_context_precision?: number;
    min_absolute_context_recall?: number;
    min_quality_score?: number;
    allow_unavailable_ragas_to_pass?: boolean;
  };
  enable_trace_replay_fallback?: boolean;
}

export interface ExperimentStatusResponse {
  experiment_id: string;
  workflow_id: string;
  experiment_type: string;
  status: string;
  created_at?: string | null;
  started_at?: string | null;
  completed_at?: string | null;
  current_phase?: string | null;
  progress_pct?: number | null;
  error?: string | null;
  report_paths?: Record<string, string>;
  has_results?: boolean;
  json_report_path?: string | null;
  markdown_report_path?: string | null;
}

export interface ExperimentResultsResponse {
  experiment_id: string;
  workflow_id: string;
  experiment_type: string;
  evaluation_mode?: string;
  status: string;
  fixed_optimization_foundation?: string[] | null;
  baseline_runtime_results: Record<string, any>;
  phase_a_foundation: Record<string, any>;
  phase_b_variable_dimensions: Record<string, any>;
  phase_c_combined: Record<string, any>;
  comparative_configurations: Record<string, any>[];
  pareto_selection: Record<string, any>;
  ragas_evaluation_model_usage: Record<string, any>;
  per_dimension_results: Record<string, any>;
  combined_result: Record<string, any>;
  single_experiment_result: Record<string, any>;
  limitations: string[];
  original_integrity_after?: Record<string, any> | null;
}

export interface OfficeEvent {
  event_id: string;
  experiment_id: string;
  timestamp: string;
  event_type: string;
  agent_id?: string | null;
  payload: Record<string, any>;
}

export interface FinalReportMetricRow {
  metric: string;
  before_value: number;
  after_value: number;
  before_display: string;
  after_display: string;
  delta_display: string;
  improvement_pct: number;
}

export interface FinalReportChangeItem {
  title: string;
  target_agents: string[];
  before_state: string;
  after_state: string;
  impact_label: string;
  risk_level: string;
}

export interface FinalReportEngineBreakdown {
  engine_id: string;
  engine_name: string;
  summary_tagline: string;
  changes_count: number;
  target_agents: string[];
  monthly_savings_usd: number;
  saved_usd_per_1k_runs: number;
  share_of_savings_pct: number;
  cost_reduction_pct: number;
  token_reduction_pct: number;
  latency_reduction_pct: number;
  before_summary: string;
  after_summary: string;
  changes: FinalReportChangeItem[];
}

export interface FinalOptimizationReport {
  workflow_name: string;
  data_basis: string;
  data_basis_label: string;
  trace_count: number;
  monthly_run_volume: number;
  files_patched_count: number;
  verification: {
    status: string;
    verdict_label: string;
    samples_checked: number;
    decision_flips: number;
    failures: string[];
    samples: Record<string, any>[];
  };
  headline: {
    monthly_savings_usd: number;
    savings_per_1k_runs_usd: number;
    cost_reduction_pct: number;
    token_reduction_pct: number;
    latency_reduction_pct: number;
    engines_applied_count: number;
    changes_applied_count: number;
  };
  before_after: FinalReportMetricRow[];
  engines: FinalReportEngineBreakdown[];
  markdown: string;
}

export interface ReportBundleResponse {
  experiment_id: string;
  workflow_id: string;
  json_report_path?: string | null;
  markdown_report_path?: string | null;
  json_report: Record<string, any>;
  markdown_report: string;
  final_report?: FinalOptimizationReport | null;
  context_audit?: Record<string, any> | null;
  context_audit_markdown?: string;
  sub_reports: Record<string, any>[];
}

export interface AgentRuntimeTelemetry {
  agent_id: string;
  state: AgentVisualState;
  current_task: string;
  speech_bubble?: string;
  model_used?: string;
  latency_seconds?: number | null;
  tokens_used?: number | null;
  cost_usd?: number | null;
  error_message?: string | null;
  parallel_group?: number | null;
  removed_fields?: string[];
  retained_fields?: string[];
  consolidated_into?: string | null;
  prompt_compressed_pct?: number | null;
  output_preview?: string | null;
}

export interface DynamicSessionBundle {
  session_id: string;
  workflow_id: string;
  raw_workflow_id?: string;
  source: string;
  provider: string;
  updated_at: number;
  summary: WorkflowSummary;
  overview: WorkflowOverviewResponse;
  baseline: BaselineResponse;
  review: WorkflowReviewResponse;
  results: ExperimentResultsResponse;
  report_bundle: ReportBundleResponse;
  diffs: { file_path: string; modified: boolean; unified_diff: string }[];
  diagnostics: Record<string, any[]>;
  verification: Record<string, any>;
  pr_markdown: string;
  context_audit?: Record<string, any> | null;
  context_audit_markdown?: string;
  detected_files: string[];
}
