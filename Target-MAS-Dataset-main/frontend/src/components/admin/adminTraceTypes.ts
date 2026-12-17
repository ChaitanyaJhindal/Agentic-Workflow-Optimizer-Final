export interface TraceSession {
  session_id: string;
  workflow_name: string;
  harness: string;
  status: string;
  turn_count: number;
  reiteration_count: number;
  llm_call_count: number;
  total_prompt_tokens: number;
  total_completion_tokens: number;
  total_awo_cost_usd: number;
  total_latency_ms: number;
  estimated_monthly_savings_usd: number;
  measured_cost_delta_pct: number;
  measured_latency_delta_pct: number;
  started_at?: number;
  updated_at?: number;
}

export interface TraceTurn {
  event_id: string;
  turn_number: number;
  trace_key: string;
  phase_in: string;
  phase_out: string;
  instruction_completed: string;
  harness_response: unknown;
  awo_instruction: unknown;
  status: string;
  latency_ms: number;
  error: string;
  created_at?: number;
}

export interface TraceIteration {
  event_id: string;
  trace_key: string;
  title: string;
  status: string;
  latency_ms: number;
  metrics: Record<string, unknown>;
  output: Record<string, unknown>;
  created_at?: number;
}

export interface TraceEvent {
  id?: number;
  event_id: string;
  session_id?: string;
  trace_key: string;
  turn_number: number;
  harness?: string;
  caller: string;
  status: string;
  title: string;
  latency_ms: number;
  cost_usd: number;
  prompt_tokens: number;
  completion_tokens: number;
  model_id: string;
  provider: string;
  input?: unknown;
  output?: unknown;
  metrics?: Record<string, unknown>;
  error: string;
  created_at?: number;
}

export interface SessionDetail {
  session: TraceSession;
  summary: {
    cost_by_model: Record<string, number>;
    cost_by_key: Record<string, number>;
    latency_by_key: Record<string, number>;
    conversation_turns: TraceTurn[];
    iterations: TraceIteration[];
  };
  events: TraceEvent[];
}

const STEP_LABELS: Record<string, string> = {
  'mcp.session.start': 'Session Start',
  'mcp.turn.discovery': 'Discovery',
  'mcp.turn.telemetry': 'Telemetry',
  'mcp.turn.targeted_fetch': 'Deep-Dive Fetch',
  'mcp.turn.wave_apply': 'Apply Wave',
  'mcp.turn.remediate': 'Fix & Re-run',
  'mcp.turn.verify': 'Verify Wave',
  'mcp.turn.status': 'Status Check',
};

export function friendlyStepLabel(traceKey: string, phaseIn?: string): string {
  if (STEP_LABELS[traceKey]) return STEP_LABELS[traceKey];
  if (phaseIn) return phaseIn.replace(/^PHASE_\d+[A-Z]?_/, '').replace(/_/g, ' ');
  return traceKey;
}

export function badgeClassForStatus(status: string): string {
  const s = (status || '').toLowerCase();
  if (s === 'ok' || s === 'completed' || s === 'pass' || s === 'passed') return 'pixel-badge pixel-badge-pass';
  if (s === 'reiterate' || s === 'warn' || s === 'active') return 'pixel-badge pixel-badge-warn';
  if (s === 'fail' || s === 'failed' || s === 'error' || s === 'aborted') return 'pixel-badge pixel-badge-fail';
  return 'pixel-badge pixel-badge-unavail';
}

export function summarizeHarnessPayload(payload: unknown): string[] {
  if (!payload || typeof payload !== 'object' || Array.isArray(payload)) {
    return payload ? [String(payload).slice(0, 80)] : [];
  }
  const obj = payload as Record<string, unknown>;
  const pills: string[] = [];
  if (typeof obj.workflow_name === 'string' && obj.workflow_name) pills.push(`Workflow: ${obj.workflow_name}`);
  if (Array.isArray(obj.agents)) pills.push(`${obj.agents.length} agent(s)`);
  if (Array.isArray(obj.edges)) pills.push(`${obj.edges.length} edge(s)`);
  if (typeof obj.trace_count === 'number') pills.push(`${obj.trace_count} traces`);
  if (Array.isArray(obj.nodes) && !obj.agents) pills.push(`${obj.nodes.length} node detail(s)`);
  if (typeof obj.wave_index === 'number') pills.push(`Wave ${obj.wave_index + 1}`);
  if (obj.tests_passed === true) pills.push('Tests passed');
  if (obj.tests_passed === false) pills.push('Tests failed');
  if (obj.main_repo_untouched === true) pills.push('Main repo untouched');
  if (obj.main_repo_untouched === false) pills.push('Sandbox violation');
  if (Array.isArray(obj.samples)) pills.push(`${obj.samples.length} sample(s)`);
  if (!pills.length) {
    const keys = Object.keys(obj).slice(0, 4);
    if (keys.length) pills.push(`Fields: ${keys.join(', ')}`);
  }
  return pills;
}

export function formatUsd(v: number): string {
  const n = Number(v || 0);
  if (n === 0) return '$0.00';
  if (n < 0.01) return `$${n.toFixed(5)}`;
  return `$${n.toFixed(2)}`;
}

export function formatMs(v: number): string {
  const n = Number(v || 0);
  if (n >= 1000) return `${(n / 1000).toFixed(2)}s`;
  return `${Math.round(n)}ms`;
}

export function formatTime(ts?: number): string {
  if (!ts) return '-';
  return new Date(ts * 1000).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', second: '2-digit' });
}

export const SAMPLE_TRACE_DETAIL: SessionDetail = {
  session: {
    session_id: 'example_antigravity_claims',
    workflow_name: 'claims_flow (Example)',
    harness: 'antigravity',
    status: 'completed',
    turn_count: 5,
    reiteration_count: 1,
    llm_call_count: 3,
    total_prompt_tokens: 1850,
    total_completion_tokens: 340,
    total_awo_cost_usd: 0.00084,
    total_latency_ms: 1420,
    estimated_monthly_savings_usd: 412.5,
    measured_cost_delta_pct: -48.5,
    measured_latency_delta_pct: -31.2,
    started_at: 1734450000,
    updated_at: 1734450045,
  },
  summary: {
    cost_by_model: { 'qwen/qwen3-235b-a22b-2507': 0.00062, 'typesafe/jev-1.14': 0.00022 },
    cost_by_key: { 'llm.openrouter.call': 0.00062, 'llm.jev.classify': 0.00022 },
    latency_by_key: {
      'mcp.turn.discovery': 18,
      'mcp.turn.telemetry': 640,
      'mcp.turn.wave_apply': 24,
      'mcp.turn.verify': 410,
      'mcp.turn.remediate': 328,
    },
    conversation_turns: [
      {
        event_id: 'ex_t1',
        turn_number: 1,
        trace_key: 'mcp.session.start',
        phase_in: 'START',
        phase_out: 'PHASE_1_DISCOVERY',
        instruction_completed: 'Initialized optimization session in isolated sandbox',
        harness_response: { workflow_name: 'claims_flow', monthly_run_volume: 25000 },
        awo_instruction: 'Inspect the workflow codebase read-only and submit agent nodes, prompts, models, and edges.',
        status: 'ok',
        latency_ms: 12,
        error: '',
      },
      {
        event_id: 'ex_t2',
        turn_number: 2,
        trace_key: 'mcp.turn.discovery',
        phase_in: 'PHASE_1_DISCOVERY',
        phase_out: 'PHASE_2_TELEMETRY',
        instruction_completed: 'Codebase AST discovery & workflow node mapping',
        harness_response: {
          agents: [{ node_id: 'intake' }, { node_id: 'approver' }],
          edges: [{ source_node: 'intake', target_node: 'approver' }],
        },
        awo_instruction: 'Aggregate local trace statistics (token counts, latency, cost) without uploading raw logs.',
        status: 'ok',
        latency_ms: 18,
        error: '',
      },
      {
        event_id: 'ex_t3',
        turn_number: 3,
        trace_key: 'mcp.turn.telemetry',
        phase_in: 'PHASE_2_TELEMETRY',
        phase_out: 'PHASE_3_WAVE_APPLY',
        instruction_completed: 'Local trace aggregation & field utilization statistics',
        harness_response: { trace_count: 15, successful_traces: 15 },
        awo_instruction: 'In .awo_sandbox/claims_flow, route intake to cheaper structured tier and trim raw_blob handoff.',
        status: 'ok',
        latency_ms: 640,
        error: '',
      },
      {
        event_id: 'ex_t4',
        turn_number: 4,
        trace_key: 'mcp.turn.verify',
        phase_in: 'PHASE_4_VERIFY',
        phase_out: 'PHASE_3_REMEDIATE',
        instruction_completed: 'Side-by-side baseline vs optimized verification sampling',
        harness_response: { wave_index: 0, tests_passed: true, main_repo_untouched: true, samples: [{ id: 's1' }] },
        awo_instruction: 'Verification rejected Wave 1 due to decision divergence on sample s1. Restore decision constraint and re-verify.',
        status: 'reiterate',
        latency_ms: 410,
        error: '',
      },
      {
        event_id: 'ex_t5',
        turn_number: 5,
        trace_key: 'mcp.turn.remediate',
        phase_in: 'PHASE_3_REMEDIATE',
        phase_out: 'COMPLETED',
        instruction_completed: 'Sandbox remediation after test/verification feedback',
        harness_response: { wave_index: 0, tests_passed: true, main_repo_untouched: true, samples: [{ id: 's1' }] },
        awo_instruction: 'Wave 1 verified with 0 decision flips and 48.5% cost reduction. Optimization complete.',
        status: 'ok',
        latency_ms: 328,
        error: '',
      },
    ],
    iterations: [
      {
        event_id: 'ex_i1',
        trace_key: 'gate.verify.fail',
        title: 'Wave 1 Verification FAILED',
        status: 'failed',
        latency_ms: 35,
        metrics: { cost_delta_pct: -75.0, latency_delta_pct: -55.0 },
        output: { decision_flips: 1, failures: ['Decision flipped APPROVE -> REJECT on s1'] },
      },
      {
        event_id: 'ex_i2',
        trace_key: 'mcp.reiterate.remediate',
        title: 'Re-iterate requested (DECISION_DIVERGENCE)',
        status: 'reiterate',
        latency_ms: 4,
        metrics: { reason_code: 'DECISION_DIVERGENCE' },
        output: { awo_instruction: 'Keep approver invariant intact and re-run Wave 1 samples.' },
      },
      {
        event_id: 'ex_i3',
        trace_key: 'improvement.wave_delta',
        title: 'Wave 1 Improvement: cost -48.5%, latency -31.2%',
        status: 'ok',
        latency_ms: 8,
        metrics: { tokens_saved: 450, baseline_cost_usd: 0.002, optimized_cost_usd: 0.00103, cost_delta_pct: -48.5, latency_delta_pct: -31.2 },
        output: {},
      },
    ],
  },
  events: [
    { event_id: 'e1', trace_key: 'mcp.connect', turn_number: 1, caller: 'mcp.initialize', status: 'ok', title: 'Harness connected (antigravity)', latency_ms: 4, cost_usd: 0, prompt_tokens: 0, completion_tokens: 0, model_id: '', provider: '', error: '' },
    { event_id: 'e2', trace_key: 'llm.jev.classify', turn_number: 3, caller: 'compiler.lowering', status: 'ok', title: 'JEV (openrouter_jev) 4 question(s)', latency_ms: 210, cost_usd: 0.00022, prompt_tokens: 420, completion_tokens: 40, model_id: 'typesafe/jev-1.14', provider: 'openrouter_jev', error: '' },
    { event_id: 'e3', trace_key: 'llm.openrouter.call', turn_number: 3, caller: 'prompt_opt.reflect', status: 'ok', title: 'openrouter -> qwen/qwen3-235b-a22b-2507', latency_ms: 390, cost_usd: 0.00062, prompt_tokens: 1430, completion_tokens: 300, model_id: 'qwen/qwen3-235b-a22b-2507', provider: 'openrouter', error: '' },
    { event_id: 'e4', trace_key: 'compiler.compile', turn_number: 3, caller: 'compiler.pass_manager', status: 'ok', title: 'Compiler Plan: 2 candidate(s)', latency_ms: 615, cost_usd: 0, prompt_tokens: 0, completion_tokens: 0, model_id: '', provider: '', error: '' },
    { event_id: 'e5', trace_key: 'improvement.wave_delta', turn_number: 5, caller: 'gate.improvement', status: 'ok', title: 'Wave 1 Improvement: cost -48.5%, latency -31.2%', latency_ms: 8, cost_usd: 0, prompt_tokens: 0, completion_tokens: 0, model_id: '', provider: '', error: '' },
  ],
};
