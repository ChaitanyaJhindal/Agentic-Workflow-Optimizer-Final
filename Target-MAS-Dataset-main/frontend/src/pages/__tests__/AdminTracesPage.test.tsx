import { fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { AdminTracesPage } from '../AdminTracesPage';
import { SAMPLE_TRACE_DETAIL } from '../../components/admin/adminTraceTypes';
import { App } from '../../App';

describe('AdminTracesPage Simple Dashboard', () => {
  beforeEach(() => {
    sessionStorage.clear();
  });

  afterEach(() => {
    vi.restoreAllMocks();
    window.history.replaceState({}, '', '/');
  });

  it('shows locked screen on 403 and supports Example Preview mode', async () => {
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response('Forbidden', { status: 403 }));

    render(<AdminTracesPage />);
    expect(await screen.findByText(/AWO Admin Traceability/i)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /Preview Example Trace/i }));
    expect(await screen.findByText(/Example Preview Mode/i)).toBeTruthy();
    expect(screen.getAllByText(/claims_flow \(Example\)/i).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/Conversation \(5\)/i)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /Exit Preview/i }));
    expect(await screen.findByText(/AWO Admin Traceability/i)).toBeTruthy();
  });

  it('unlocks with admin key, renders conversation/improvements/cost tabs, filters events, and toggles key legend', async () => {
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input, init) => {
      const url = typeof input === 'string' ? input : input.toString();
      const hdrs = (init?.headers ?? {}) as Record<string, string>;
      if (hdrs['X-AWO-Admin-Key'] !== 'owner-secret-key') {
        return new Response('Forbidden', { status: 403 });
      }
      if (url.includes('/api/v2/admin/traces/keys')) {
        return new Response(
          JSON.stringify({ keys: { 'mcp.turn.discovery': 'Harness submitted codebase structure' } }),
          { status: 200 }
        );
      }
      if (url.includes('/api/v2/admin/traces/sessions/example_antigravity_claims')) {
        return new Response(JSON.stringify(SAMPLE_TRACE_DETAIL), { status: 200 });
      }
      if (url.includes('/api/v2/admin/traces/sessions')) {
        return new Response(JSON.stringify({ sessions: [SAMPLE_TRACE_DETAIL.session], count: 1 }), { status: 200 });
      }
      return new Response('{}', { status: 200 });
    });

    render(<AdminTracesPage />);
    const input = await screen.findByPlaceholderText(/Enter X-AWO-Admin-Key/i);
    fireEvent.change(input, { target: { value: 'owner-secret-key' } });
    fireEvent.click(screen.getByRole('button', { name: /Unlock Dashboard/i }));

    expect(await screen.findByText(/AWO Admin Trace Console/i)).toBeTruthy();
    expect(await screen.findByText(/Conversation \(5\)/i)).toBeTruthy();
    expect(screen.getByText(/2 agent\(s\)/i)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /Improvements & Retries/i }));
    expect((await screen.findAllByText(/DECISION_DIVERGENCE/i)).length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByRole('button', { name: /Cost & Events/i }));
    expect(await screen.findByText(/Cost Breakdown by Model/i)).toBeTruthy();
    expect(screen.getAllByText(/qwen\/qwen3-235b-a22b-2507/i).length).toBeGreaterThanOrEqual(1);

    fireEvent.click(screen.getByRole('button', { name: 'LLM / JEV' }));
    expect(screen.getByText(/Filter Events \(2\)/i)).toBeTruthy();

    fireEvent.click(screen.getByRole('button', { name: /Key Legend/i }));
    await waitFor(() => {
      expect(screen.getByText(/Harness submitted codebase structure/i)).toBeTruthy();
    });
  });

  it('keeps AdminTracesPage hidden from regular App routes without ?admin=traces or #admin', () => {
    window.history.replaceState({}, '', '/');
    vi.spyOn(globalThis, 'fetch').mockResolvedValue(new Response(JSON.stringify({ workflows: [], sessions: [], events: [] }), { status: 200 }));
    render(<App />);
    expect(screen.queryByText(/AWO Admin Traceability/i)).toBeNull();
  });
});
