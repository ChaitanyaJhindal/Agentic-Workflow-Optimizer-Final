import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { EnterprisePage } from '../EnterprisePage';

vi.mock('../../services/staticMode', () => ({
  isStaticDemoMode: () => false,
}));

class MockWebSocket {
  onopen: (() => void) | null = null;
  onclose: (() => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  close = vi.fn();
  constructor(_url: string) {
    setTimeout(() => this.onopen?.(), 0);
  }
}

describe('EnterprisePage 3-Option Visual Platform', () => {
  beforeEach(() => {
    vi.stubGlobal('WebSocket', MockWebSocket as unknown as typeof WebSocket);
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString();
      if (url.includes('/api/v2/pool')) {
        return new Response(
          JSON.stringify({
            active_provider: 'openrouter',
            groq_pool: { total_slots: 20, healthy_slots: 20, slots: [] },
            openrouter: { configured: true, masked_key: 'sk-o...8093', default_model: 'openai/gpt-oss-120b' },
          }),
          { status: 200 }
        );
      }
      if (url.includes('/api/v2/savings')) {
        return new Response(
          JSON.stringify({
            summary: {
              tenant_id: 'default',
              total_events: 2,
              total_tokens_saved: 500,
              total_baseline_cost_usd: 0.02,
              total_optimized_cost_usd: 0.002,
              total_saved_usd: 0.018,
              effective_savings_pct: 90,
              chain_integrity: { valid: true, entries_checked: 2 },
            },
            invoice: { verified_savings_usd: 0.018, gain_share_pct: 20, gain_share_fee_usd: 0.0036, net_customer_retained_usd: 0.0144, chain_verified: true },
          }),
          { status: 200 }
        );
      }
      if (url.includes('/api/v2/activity')) {
        return new Response(JSON.stringify({ events: [] }), { status: 200 });
      }
      if (url.includes('/api/v2/skill')) {
        return new Response(
          JSON.stringify({
            skill_name: 'awo-optimize',
            version: '2.1.0',
            repo_root: '.',
            python_executable: 'python',
            skill_markdown: '# AWO v2.1 Skill',
            mcp_configs: { antigravity: { mcpServers: { 'awo-optimizer': {} } }, cursor: {}, claude_code: {}, windsurf: {} },
            mcp_tools: [{ name: 'awo_optimize_anything', role: 'Drop anything' }],
            cli_commands: ['awo mcp'],
          }),
          { status: 200 }
        );
      }
      if (url.includes('/api/v2/verify')) {
        return new Response(
          JSON.stringify({
            workflow_id: 'byo_coding_agent_demo',
            passed: true,
            sample_count: 1,
            tier0_syntax_schema_pass_rate: 1.0,
            tier1_structural_decision_score: 1.0,
            tier1_decision_flips: 0,
            tier2_semantic_cosine: 0.96,
            failures: [],
          }),
          { status: 200 }
        );
      }
      if (url.includes('/api/v2/proxy/v1/chat/completions')) {
        return new Response(
          JSON.stringify({
            id: 'dryrun-1',
            model: 'openai/gpt-4.1-nano',
            choices: [{ index: 0, message: { role: 'assistant', content: 'OK' } }],
            awo_metadata: { cached: false, routed_model: 'openai/gpt-4.1-nano', saved_usd: 0.0005 },
          }),
          { status: 200, headers: { 'X-AWO-Cache': 'MISS', 'X-AWO-Model-Routed': 'openai/gpt-4.1-nano', 'X-AWO-Saved-USD': '0.0005' } }
        );
      }
      return new Response('{}', { status: 200 });
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('renders 3 integration option cards, Option 2 verify flow, and Option 3 proxy demo', async () => {
    render(<EnterprisePage />);
    expect(screen.getByText('Option 1: Drop Anything')).toBeInTheDocument();
    expect(screen.getByText('Option 2: Coding Agent Skill + MCP')).toBeInTheDocument();
    expect(screen.getByText('Option 3: 1-Line Live Proxy & PR Bot')).toBeInTheDocument();
    expect(screen.getByText(/LIVE OPTIMIZATION PIPELINE/i)).toBeInTheDocument();

    fireEvent.click(screen.getByText('Option 2: Coding Agent Skill + MCP'));
    expect(await screen.findByText(/INTERACTIVE 4-TIER EQUIVALENCE GATE CHECKER/i)).toBeInTheDocument();
    fireEvent.click(screen.getByText(/Verify Candidate \(Pass Gate\)/i));
    await waitFor(() => expect(screen.getByText(/PASSED — SAFE TO MERGE/i)).toBeInTheDocument());

    fireEvent.click(screen.getByText('Option 3: 1-Line Live Proxy & PR Bot'));
    expect(await screen.findByText(/Run 2x Cache-Hit Demo/i)).toBeInTheDocument();
    fireEvent.click(screen.getByText(/Run 2x Cache-Hit Demo/i));
    await waitFor(() => {
      const calls = vi.mocked(globalThis.fetch).mock.calls.filter(([u]) => String(u).includes('/proxy/v1/chat/completions'));
      expect(calls.length).toBe(2);
    });
  });
});
