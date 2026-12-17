import { render, screen } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';
import { ResultsPage } from '../ResultsPage';
import { useWorkplaceStore } from '../../store/workplaceStore';

describe('ResultsPage Standard Final Optimization Report', () => {
  beforeEach(() => {
    useWorkplaceStore.setState({
      overview: {
        workflow_id: 'wf_demo',
        workflow_name: 'claims_flow',
        baseline_model: 'openai/gpt-oss-120b',
        llm_provider: 'openrouter',
        agents: [],
        execution_order: [],
        historical_baseline: {
          source: 'dynamic_runtime_traces',
          re_executed: false,
          groq_api_calls: 0,
          matched_input_count: 15,
          metrics: {},
        },
        approved_candidates: [],
        discovered_candidates_by_dimension: {},
      },
      baseline: {
        workflow_id: 'wf_demo',
        source: 'dynamic_runtime_traces',
        execution_mode: 'dynamic_runtime_or_static_walkthrough',
        re_executed: false,
        groq_api_calls: 0,
        total_historical_traces_found: 15,
        matched_input_count: 15,
        unmatched_input_count: 0,
        excluded_records: [],
        execution_order: [],
        historical_model: 'openai/gpt-oss-120b',
        metrics: { workflow_mean_tokens: 3000, workflow_mean_latency_seconds: 3.0 },
        traces: [],
      },
      activeSessionBundle: {
        session_id: 'wf_demo',
        workflow_id: 'wf_demo',
        source: 'mcp_agent',
        provider: 'openrouter',
        updated_at: 1700000000,
        summary: {
          workflow_id: 'wf_demo',
          workflow_name: 'claims_flow',
          agent_count: 2,
          baseline_model: 'openai/gpt-oss-120b',
          llm_provider: 'openrouter',
          has_historical_traces: true,
          historical_trace_count: 15,
          telemetry_mode: 'measured',
          verification_status: 'passed',
          decision_flips: 0,
          verification_sample_count: 12,
          estimated_cost_reduction_pct: 55,
          estimated_token_reduction_pct: 45,
          estimated_latency_reduction_pct: 32,
          has_approved_scope: true,
          approved_candidate_count: 2,
          has_discovery_report: true,
          estimated_monthly_savings_usd: 420.0,
        },
        overview: {} as any,
        baseline: {} as any,
        review: { workflow_id: 'wf_demo', has_discovery_report: true, has_approved_scope: true, approved_candidate_ids: [], summary: {}, dimension_counts: [], candidates: [] },
        results: {} as any,
        report_bundle: {} as any,
        diffs: [],
        diagnostics: {},
        verification: { passed: true, tier1_decision_flips: 0, sample_count: 12 },
        pr_markdown: '',
        detected_files: [],
      },
      activeReportBundle: {
        experiment_id: 'wf_demo',
        workflow_id: 'wf_demo',
        json_report: {},
        markdown_report: '# Final Optimization Report — claims_flow',
        sub_reports: [],
        final_report: {
          workflow_name: 'claims_flow',
          data_basis: 'verified_measured',
          data_basis_label: 'Verified End-to-End (12 live samples + 15 traces)',
          trace_count: 15,
          monthly_run_volume: 100000,
          files_patched_count: 2,
          verification: {
            status: 'passed',
            verdict_label: 'Verified — Passed',
            samples_checked: 12,
            decision_flips: 0,
            failures: [],
            samples: [],
          },
          headline: {
            monthly_savings_usd: 420.0,
            savings_per_1k_runs_usd: 4.2,
            cost_reduction_pct: 55.0,
            token_reduction_pct: 45.0,
            latency_reduction_pct: 32.0,
            engines_applied_count: 2,
            changes_applied_count: 2,
          },
          before_after: [
            { metric: 'Cost per 1,000 Runs', before_value: 7.5, after_value: 3.3, before_display: '$7.50', after_display: '$3.30', delta_display: '-$4.20', improvement_pct: 56.0 },
            { metric: 'Tokens per Run', before_value: 3000, after_value: 1650, before_display: '3,000 tok', after_display: '1,650 tok', delta_display: '-45.0%', improvement_pct: 45.0 },
          ],
          engines: [
            {
              engine_id: 'model_selection',
              engine_name: 'Model Routing Engine',
              summary_tagline: 'Routes each workflow step to the optimal cost-and-accuracy model tier.',
              changes_count: 1,
              target_agents: ['intake'],
              monthly_savings_usd: 280.0,
              saved_usd_per_1k_runs: 2.8,
              share_of_savings_pct: 66.7,
              cost_reduction_pct: 40.0,
              token_reduction_pct: 0,
              latency_reduction_pct: 25.0,
              before_summary: 'Model: openai/gpt-oss-120b',
              after_summary: 'Model: openai/gpt-oss-20b',
              changes: [{ title: 'Route intake step cleanly', target_agents: ['intake'], before_state: 'Model: openai/gpt-oss-120b', after_state: 'Model: openai/gpt-oss-20b', impact_label: '-40%', risk_level: 'low' }],
            },
            {
              engine_id: 'context_bloat',
              engine_name: 'Context & Memory Engine',
              summary_tagline: 'Removes unused context blocks, redundant instructions, and turn-decay bloat.',
              changes_count: 1,
              target_agents: ['approver'],
              monthly_savings_usd: 140.0,
              saved_usd_per_1k_runs: 1.4,
              share_of_savings_pct: 33.3,
              cost_reduction_pct: 15.0,
              token_reduction_pct: 45.0,
              latency_reduction_pct: 12.0,
              before_summary: 'Full unpruned prompt/context blocks',
              after_summary: 'Dead context & redundant rules stripped',
              changes: [{ title: 'Strip dead schema block', target_agents: ['approver'], before_state: 'Full', after_state: 'Stripped', impact_label: '-45%', risk_level: 'low' }],
            },
          ],
          markdown: '# Final Optimization Report — claims_flow\n\n## Before vs. After Impact\n| Metric | Before | After |\n| :--- | ---: | ---: |\n| Cost | $7.50 | $3.30 |',
        },
      },
    });
  });

  afterEach(() => {
    useWorkplaceStore.setState({ overview: null, baseline: null, activeSessionBundle: null, activeReportBundle: null });
  });

  it('renders standardized Before vs After table and per-engine savings breakdown without internal jargon', () => {
    const { container } = render(<ResultsPage />);
    expect(screen.getByText('Verified — Passed')).toBeInTheDocument();
    expect(screen.getByText('Before vs. After Comparison')).toBeInTheDocument();
    expect(screen.getByText('Cost per 1,000 Runs')).toBeInTheDocument();
    expect(screen.getByText('Optimization Breakdown by Engine (2)')).toBeInTheDocument();
    expect(screen.getByText('Model Routing Engine')).toBeInTheDocument();
    expect(screen.getByText('Context & Memory Engine')).toBeInTheDocument();
    expect(screen.getByText('Model: openai/gpt-oss-120b')).toBeInTheDocument();
    expect(screen.getByText('Model: openai/gpt-oss-20b')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: /Print \/ PDF/i })).toBeInTheDocument();

    const text = container.textContent ?? '';
    expect(text).not.toMatch(/RAGAS|Pareto|Bellman|Bernstein|LibCST|SQLite|JEV/i);
  });
});
