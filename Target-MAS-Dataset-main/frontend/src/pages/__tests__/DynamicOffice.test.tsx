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
          dependencies: [],
          input_fields: ['doc'],
          output_fields: ['json'],
          model: 'openai/gpt-oss-120b',
          historical_mean_latency_seconds: 0.9,
          historical_mean_tokens: 400,
        },
      ],
      execution_order: ['extractor_node'],
      historical_baseline: {
        source: 'static_code_ir',
        re_executed: false,
        groq_api_calls: 0,
        matched_input_count: 0,
        metrics: { mean_latency_seconds: 0.9, mean_tokens: 400 },
      },
      approved_candidates: [],
      discovered_candidates_by_dimension: {
        caching: [
          {
            candidate_id: 'cache_prefix_extractor_node',
            dimension: 'caching',
            optimization_type: 'caching',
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
      metrics: { workflow_mean_latency_seconds: 0.9, workflow_mean_tokens: 400 },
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
      candidates: [],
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
      json_report: {},
      markdown_report: '# Audit',
      sub_reports: [],
    },
    diffs: [],
    diagnostics: {},
    verification: {},
    pr_markdown: '# Audit',
    detected_files: [],
  };
}

describe('Dynamic 2D Office & Zero Hardcoded Workflows', () => {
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
      activeTab: 'office',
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

  it('shows MCP-only empty state with 0 hardcoded workflows and opens MCP & Skill tab on click', async () => {
    const fetchSpy = vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const u = String(input);
      if (u.includes('/api/v2/sessions')) return new Response('[]', { status: 200 });
      return new Response('{}', { status: 200 });
    });

    render(<App />);
    expect(await screen.findByText(/DYNAMIC AGENTIC OFFICE — READY FOR YOUR CODING AGENT/i)).toBeInTheDocument();
    expect(screen.queryByText(/recruitment_screening/i)).toBeNull();
    expect(screen.queryByText(/Drop Anything/i)).toBeNull();
    expect(screen.queryByText(/Live Proxy/i)).toBeNull();
    expect(screen.queryByText('Experiments')).toBeNull();
    expect(fetchSpy.mock.calls.some(([u]) => String(u).includes('/api/workflows'))).toBe(false);

    fireEvent.click(screen.getByText(/Connect Coding Agent \(MCP \+ SKILL\.md\)/i));
    expect(useWorkplaceStore.getState().activeTab).toBe('enterprise');
    expect(useWorkplaceStore.getState().enterpriseOption).toBe('skill_mcp');
  });

  it('hydrates Pixel Office from /api/v2/sessions and auto-switches on live WebSocket session_updated', async () => {
    let sessionsList = [makeBundle('sess_first', 'first_drop_app', 'drop_ui', 'Intake Worker').summary];
    const bundles: Record<string, any> = {
      sess_first: makeBundle('sess_first', 'first_drop_app', 'drop_ui', 'Intake Worker'),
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
    expect(await screen.findByText(/Canvas:first_drop_app:1/i)).toBeInTheDocument();
    expect(screen.getByText('6. Caching / KV')).toBeInTheDocument();

    // Simulate a live external MCP agent optimization pushing a new session via WS /ws/enterprise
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
  });
});
