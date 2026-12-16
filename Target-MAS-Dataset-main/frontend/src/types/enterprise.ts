export type EnterpriseOptionId = 'skill_mcp';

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
