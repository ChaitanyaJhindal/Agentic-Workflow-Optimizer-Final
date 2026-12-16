import { render, screen, fireEvent, waitFor } from '@testing-library/react';
import { describe, it, expect, beforeEach, afterEach, vi } from 'vitest';
import { EnterprisePage } from '../EnterprisePage';

vi.mock('../../services/staticMode', () => ({
  isStaticDemoMode: () => false,
}));

class MockWebSocket {
  onopen: (() => void) | null = null;
  onclose: ((ev: { code: number }) => void) | null = null;
  onerror: (() => void) | null = null;
  onmessage: ((ev: { data: string }) => void) | null = null;
  close = vi.fn();
  constructor(_url: string) {
    setTimeout(() => this.onopen?.(), 0);
  }
}

describe('EnterprisePage Streamlined Connect UI', () => {
  beforeEach(() => {
    vi.stubGlobal('WebSocket', MockWebSocket as unknown as typeof WebSocket);
    vi.spyOn(globalThis, 'fetch').mockImplementation(async (input) => {
      const url = typeof input === 'string' ? input : input.toString();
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
            remote_mcp_url: 'https://awo.example.com/mcp',
            skill_markdown: '# AWO v2.1 Skill',
            remote_mcp_configs: {
              antigravity: { mcpServers: { 'awo-optimizer': { serverUrl: 'https://awo.example.com/mcp' } } },
              cursor: { mcpServers: { 'awo-optimizer': { url: 'https://awo.example.com/mcp' } } },
              claude_code: { mcpServers: { 'awo-optimizer': { type: 'http', url: 'https://awo.example.com/mcp' } } },
              windsurf: { mcpServers: { 'awo-optimizer': { serverUrl: 'https://awo.example.com/mcp' } } },
            },
            mcp_configs: {
              antigravity: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
              cursor: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
              claude_code: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
              windsurf: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
            },
            mcp_tools: [
              { name: 'awo_begin_optimization', role: 'Start stateful closed-loop optimization' },
            ],
            cli_commands: ['awo mcp'],
          }),
          { status: 200 }
        );
      }
      return new Response('{}', { status: 200 });
    });
  });

  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it('renders 3-step Connect setup and 4-stage MCP pipeline without internal tool cards or legacy clutter', async () => {
    render(<EnterprisePage />);

    expect(screen.getByText(/Connect Your Coding Agent/i)).toBeInTheDocument();
    expect(screen.getByText(/Step 1 — Add MCP Server/i)).toBeInTheDocument();
    expect(screen.getByText(/Step 2 — Add/i)).toBeInTheDocument();
    expect(screen.getByText(/Step 3 — Optimize Your Repo/i)).toBeInTheDocument();
    expect(screen.getByText(/Copy SKILL\.md/i)).toBeInTheDocument();
    expect(screen.getByText(/Download SKILL\.md/i)).toBeInTheDocument();

    // 4-stage MCP pipeline
    expect(screen.getByText('1. Inspect')).toBeInTheDocument();
    expect(screen.getByText('2. Optimize')).toBeInTheDocument();
    expect(screen.getByText('3. Verify')).toBeInTheDocument();
    expect(screen.getByText('4. Ready')).toBeInTheDocument();

    fireEvent.click(screen.getByText('Cursor'));
    expect(screen.getByText('.cursor/mcp.json')).toBeInTheDocument();
    expect(screen.getByText('.cursor/rules/awo-optimize.mdc')).toBeInTheDocument();

    fireEvent.click(screen.getByText('Advanced: Run Local Stdio MCP'));
    await waitFor(() => expect(screen.getByText(/"command": "python"/i)).toBeInTheDocument());

    // Internal tool cards and legacy clutter removed
    expect(screen.queryByText('awo_begin_optimization')).toBeNull();
    expect(screen.queryByText('3. Index')).toBeNull();
    expect(screen.queryByText(/Drop Anything/i)).toBeNull();
    expect(screen.queryByText(/RAGAS/i)).toBeNull();
    expect(screen.queryByText(/Groq/i)).toBeNull();
  });
});
