export type EnterpriseOptionId = 'drop' | 'skill_mcp' | 'proxy_pr';

export interface PoolSlot {
  slot_id: string;
  env_name: string;
  masked_key: string;
  state: string;
}

export interface PoolResponse {
  active_provider: string;
  groq_pool: {
    total_slots: number;
    healthy_slots: number;
    slots: PoolSlot[];
  };
  openrouter: {
    configured: boolean;
    masked_key: string;
    default_model: string;
  };
}

export interface SavingsResponse {
  summary: {
    tenant_id: string;
    total_events: number;
    total_tokens_saved: number;
    total_baseline_cost_usd: number;
    total_optimized_cost_usd: number;
    total_saved_usd: number;
    effective_savings_pct: number;
    chain_integrity: {
      valid: boolean;
      entries_checked: number;
      head_hash?: string;
    };
  };
  invoice: {
    verified_savings_usd: number;
    gain_share_pct: number;
    gain_share_fee_usd: number;
    net_customer_retained_usd: number;
    chain_verified: boolean;
  };
}

export interface ActivityEvent {
  id: number;
  event_id: string;
  session_id: string;
  source: string;
  stage: string;
  status: string;
  title: string;
  detail: string;
  metrics: Record<string, any>;
  created_at: number;
}

export interface PipelineStep {
  step: string;
  label: string;
  status: string;
  duration_ms: number;
  detail: string;
  metrics: Record<string, any>;
}

export interface DropResult {
  session_id?: string;
  workflow_id: string;
  provider: string;
  pipeline_steps?: PipelineStep[];
  detected_files?: string[];
  uploaded_files?: { file_path: string; bytes: number; kind: string }[];
  pr_markdown?: string;
  graph: {
    workflow_id: string;
    languages: string[];
    frameworks_detected: string[];
    nodes: any[];
    edges: any[];
  };
  stats: Record<string, any>;
  index_counts: Record<string, number>;
  diagnostics: Record<string, any[]>;
  question_answer?: Record<string, any> | null;
  plan: {
    estimated_total_monthly_savings_usd: number;
    candidates: any[];
    pareto_candidate_ids?: string[];
  };
  diffs: { file_path: string; modified: boolean; unified_diff: string }[];
}

export interface SkillBundleResponse {
  skill_name: string;
  version: string;
  repo_root: string;
  python_executable: string;
  remote_mcp_url?: string;
  auth_required?: boolean;
  skill_markdown: string;
  remote_mcp_configs?: Record<string, any>;
  mcp_configs: Record<string, any>;
  mcp_tools: { name: string; role: string }[];
  cli_commands: string[];
}

export interface VerifyGateResult {
  workflow_id: string;
  passed: boolean;
  sample_count: number;
  tier0_syntax_schema_pass_rate: number;
  tier1_structural_decision_score: number;
  tier1_decision_flips: number;
  tier2_semantic_cosine: number;
  tier3_swap_judge_score?: number | null;
  failures: string[];
}

export interface PrLintResult {
  workflow_id: string;
  nodes_scanned: number;
  frameworks_detected: string[];
  projected_monthly_savings_usd: number;
  passed: boolean;
  findings: any[];
  markdown_comment: string;
}

export interface ProxyPlayRun {
  run_index: number;
  cache_status: string;
  routed_model: string;
  saved_usd: string;
  content: string;
  latency_label: string;
  simulate: boolean;
}
