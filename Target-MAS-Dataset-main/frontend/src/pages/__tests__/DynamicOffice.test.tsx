import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { App } from '../../App';
import { useWorkplaceStore } from '../../store/workplaceStore';

vi.mock('../../office/OfficeCanvas', () => ({
  OfficeCanvas: ({ overview }: { overview: any }) => (
    <div data-testid="mock-office-canvas">
      Canvas:{overview?.workflow_name}:{overview?.agents?.length ?? 0}
    </div>
  ),
}));

const CREATED_INSTANCES: MockWs[] = [];

class MockWs {
  onopen: (() => void) | null = null;
  onclose: ((ev: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  close = vi.fn();
  constructor(_url: string) {
    CREATED_INSTANCES.push(this);
    setTimeout(() => this.onopen?.(), 0);
  }
}

function makeBundle(sid: string, name: string, source: string, agentName: string) {
  return {
    session_id: sid,
    workflow_id: sid,
    source,
    provider: 'openrouter',
    updated_at: 1700000000,
    summary: {
      workflow_id: sid,
      session_id: sid,
      workflow_name: name,
      source,
      agent_count: 1,
      baseline_model: 'openai/gpt-oss-120b',
      llm_provider: 'openrouter',
      has_historical_traces: false,
      historical_trace_count: 0,
      telemetry_mode: 'static_estimate',
      verification_status: 'passed',
      decision_flips: 0,
      verification_sample_count: 12,
      estimated_cost_reduction_pct: 40,
      estimated_token_reduction_pct: 25,
      estimated_latency_reduction_pct: 15,
      has_approved_scope: true,
      approved_candidate_count: 1,
      has_discovery_report: true,
      estimated_monthly_savings_usd: 145.5,
      candidate_count: 1,
      frameworks_detected: ['openai-sdk'],
      languages: ['python'],
    },
    overview: {
      workflow_id: sid,
      workflow_name: name,
      baseline_model: 'openai/gpt-oss-120b',
      llm_provider: 'openrouter',
      agents: [
        {
          agent_id: 'extractor_node',
          agent_name: agentName,
          role: 'openai-sdk • llm_call',
          responsibilities: ['Extract JSON'],
          source_file: 'agents/extractor.py',
          start_line: 12,
          dependencies: [],
          input_fields: ['doc'],
          output_fields: ['json'],
          model: 'openai/gpt-oss-120b',
          historical_mean_latency_seconds: null,
          historical_mean_tokens: null,
        },
      ],
      execution_order: ['extractor_node'],
      historical_baseline: {
        source: 'static_code_ir',
        re_executed: false,
        groq_api_calls: 0,
        matched_input_count: 0,
        metrics: { mean_latency_seconds: 0, mean_tokens: 0 },
      },
      approved_candidates: [],
      discovered_candidates_by_dimension: {
        caching: [
          {
            candidate_id: 'cache_prefix_extractor_node',
            dimension: 'caching',
            optimization_type: 'caching',
            title: 'Enable prefix caching on extractor prompt',
            target_agents: ['extractor_node'],
            estimated_cost_reduction_pct: 40,
          },
        ],
      },
    },
    baseline: {
      workflow_id: sid,
      source: 'static_code_ir',
      execution_mode: 'dynamic_runtime_or_static_walkthrough',
      re_executed: false,
      groq_api_calls: 0,
      total_historical_traces_found: 0,
      matched_input_count: 0,
      unmatched_input_count: 0,
      excluded_records: [],
      execution_order: ['extractor_node'],
      historical_model: 'openai/gpt-oss-120b',
      metrics: { workflow_mean_latency_seconds: 0, workflow_mean_tokens: 0 },
      traces: [],
      replay_traces: [],
    },
    review: {
      workflow_id: sid,
      has_discovery_report: true,
      has_approved_scope: true,
      approved_candidate_ids: [],
      summary: {},
      dimension_counts: [],
      candidates: [
        {
          candidate_id: 'cache_prefix_extractor_node',
          dimension: 'caching',
          dimension_label: 'KV Prefix & Semantic Caching',
          title: 'Enable prefix caching on extractor prompt',
          tier: 'Tier 1',
          target_agents: ['extractor_node'],
          estimated_cost_reduction_pct: 40,
          estimated_savings_usd_per_1k_runs: 2.91,
          risk_level: 'low',
          requires_validation: false,
          requires_risk_acknowledgement: false,
          eligible: true,
          already_approved: true,
        },
      ],
    },
    results: {
      experiment_id: sid,
      workflow_id: sid,
      experiment_type: 'dynamic',
      evaluation_mode: 'equivalence',
      status: 'completed',
      baseline_runtime_results: {},
      phase_a_foundation: {},
      phase_b_variable_dimensions: {},
      phase_c_combined: {},
      comparative_configurations: [],
      pareto_selection: {},
      ragas_evaluation_model_usage: {},
      per_dimension_results: {},
      combined_result: {},
      single_experiment_result: {},
      limitations: [],
    },
    report_bundle: {
      experiment_id: sid,
      workflow_id: sid,
      json_report_path: null,
      markdown_report_path: null,
      json_report: { workflow: name },
      markdown_report: '# Audit Summary\n\n- Saved $145.50/mo via prefix caching.',
      sub_reports: [],
    },
    diffs: [
      { file_path: 'agents/extractor.py', modified: true, unified_diff: '--- a/agents/extractor.py\n+++ b/agents/extractor.py\n+cache_control=True' },
      { file_path: 'agents/other_unrelated.py', modified: true, unified_diff: '--- a/agents/other_unrelated.py\n+++ b/agents/other_unrelated.py\n+unrelated_change=1' },
    ],
    diagnostics: {},
    verification: { passed: true, tier1_decision_flips: 0, sample_count: 12 },
    pr_markdown: '# Audit Summary',
    detected_files: [],
  };
}

describe('Streamlined 3-Tab SWE UI & Dynamic 2D Office', () => {
  beforeEach(() => {
    CREATED_INSTANCES.length = 0;
    vi.stubGlobal('WebSocket', MockWs as unknown as typeof WebSocket);
    useWorkplaceStore.setState({
      workflows: [],
      selectedWorkflowId: '',
      activeSessionBundle: null,
      overview: null,
      baseline: null,
      reviewData: null,
      activeExperimentResults: null,
      activeReportBundle: null,
      activeTab: 'enterprise',
      enterpriseOption: 'skill_mcp',
      events: [],
      enterpriseEvents: [],
      agentTelemetry: {},
      loading: false,
      error: null,
      authRequired: false,
    });
  });

  afterEach(() => {
    useWorkplaceStore.getState().disconnectSocket();
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('lands cleanly on Connect when 0 sessions exist with no legacy tabs or SFX button', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const u = String(input);
      if (u.includes('/api/v2/sessions')) return new Response('[]', { status: 200 });
      return new Response('{}', { status: 200 });
    });

    render(<App />);
    expect(await screen.findByText(/Connect Your Coding Agent/i)).toBeInTheDocument();
    expect(screen.queryByText(/recruitment_screening/i)).toBeNull();
    expect(screen.queryByText('Quality Lab')).toBeNull();
    expect(screen.queryByText('Performance')).toBeNull();
    expect(screen.queryByText('Reports')).toBeNull();
    expect(screen.queryByText(/SFX On|Muted/i)).toBeNull();
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes('/api/workflows'))).toBe(false);
  });

  it('auto-opens 2D Pixel Office on active session, shows only active lenses, filters diffs per agent, and renders Results & Diffs cleanly', async () => {
    let sessionsList = [makeBundle('sess_first', 'first_app', 'mcp_agent', 'Intake Worker').summary];
    const bundles: Record<string, any> = {
      sess_first: makeBundle('sess_first', 'first_app', 'mcp_agent', 'Intake Worker'),
      sess_mcp_new: makeBundle('sess_mcp_new', 'mcp_repo_live', 'mcp_agent', 'Live MCP Agent'),
    };

    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const u = String(input);
      if (u.endsWith('/api/v2/sessions')) return new Response(JSON.stringify(sessionsList), { status: 200 });
      if (u.includes('/api/v2/sessions/sess_first')) return new Response(JSON.stringify(bundles.sess_first), { status: 200 });
      if (u.includes('/api/v2/sessions/sess_mcp_new')) return new Response(JSON.stringify(bundles.sess_mcp_new), { status: 200 });
      return new Response('{}', { status: 200 });
    });

    render(<App />);
    expect(await screen.findByText(/Canvas:first_app:1/i)).toBeInTheDocument();
    // Only active lenses shown without 1..7 numbering
    expect(screen.getByText('Caching (1)')).toBeInTheDocument();
    expect(screen.queryByText('6. Caching / KV')).toBeNull();
    expect(screen.queryByText(/Model Routing/)).toBeNull();
    // No OPENROUTER leak or Unavailable spam
    expect(screen.queryByText(/OPENROUTER/i)).toBeNull();
    expect(screen.queryByText('Unavailable')).toBeNull();
    // AgentInspector filters diffs strictly to extractor.py (not other_unrelated.py)
    expect(screen.getByText(/cache_control=True/)).toBeInTheDocument();
    expect(screen.queryByText(/unrelated_change=1/)).toBeNull();

    // Live WebSocket switch
    sessionsList = [bundles.sess_mcp_new.summary, ...sessionsList];
    const ws = CREATED_INSTANCES[0];
    ws.onmessage?.({
      data: JSON.stringify({
        id: 99,
        event_id: 'evt_live_sync',
        session_id: 'sess_mcp_new',
        source: 'mcp_agent',
        stage: 'session_updated',
        status: 'completed',
        title: 'Office synced: mcp_repo_live',
        detail: '1 agent(s)',
        metrics: { session_id: 'sess_mcp_new', workflow_id: 'mcp_repo_live', source: 'mcp_agent' },
        created_at: Date.now() / 1000,
      }),
    });

    await waitFor(() => {
      expect(screen.getByText(/Canvas:mcp_repo_live:1/i)).toBeInTheDocument();
    });

    // Switch to Results & Diffs tab
    fireEvent.click(screen.getByRole('button', { name: /Results & Diffs/i }));
    expect(screen.getByText('Verified — Passed')).toBeInTheDocument();
    expect(screen.getByText('$145.50/mo')).toBeInTheDocument();
    expect(screen.getByText('Audit Summary')).toBeInTheDocument();
    expect(screen.queryByText(/RAGAS/i)).toBeNull();
    expect(screen.queryByText(/Pareto/i)).toBeNull();
    expect(screen.queryByText(/sqlite:\/\//i)).toBeNull();
    expect(screen.queryByText(/tfidf/i)).toBeNull();
  });
});
