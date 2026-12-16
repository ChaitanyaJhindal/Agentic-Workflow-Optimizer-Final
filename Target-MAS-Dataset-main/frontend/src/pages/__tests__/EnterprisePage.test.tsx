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

describe('EnterprisePage MCP & Skill Streamlined UI', () => {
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
              { name: 'awo_submit_observation', role: 'Submit compact observation' },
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

  it('renders only MCP + Skill onboarding and live pipeline stream without ZIP/Proxy/Groq clutter', async () => {
    render(<EnterprisePage />);

    expect(screen.getByText(/CONNECT YOUR CODING AGENT \(MCP \+ SKILL\.md\)/i)).toBeInTheDocument();
    expect(screen.getByText(/Copy SKILL\.md/i)).toBeInTheDocument();
    expect(screen.getByText(/Download SKILL\.md/i)).toBeInTheDocument();
    expect(screen.getByText('Remote Hosted MCP (Zero Install)')).toBeInTheDocument();
    expect(screen.getByText('Local Stdio MCP')).toBeInTheDocument();
    expect(screen.getByText('Antigravity')).toBeInTheDocument();
    expect(screen.getByText('Cursor')).toBeInTheDocument();
    expect(screen.getByText('Claude Code')).toBeInTheDocument();
    expect(screen.getByText('Windsurf')).toBeInTheDocument();
    expect(await screen.findByText('awo_begin_optimization')).toBeInTheDocument();
    expect(screen.getByText(/LIVE OPTIMIZATION PIPELINE/i)).toBeInTheDocument();

    fireEvent.click(screen.getByText('Cursor'));
    expect(screen.getByText('.cursor/mcp.json')).toBeInTheDocument();

    fireEvent.click(screen.getByText('Local Stdio MCP'));
    await waitFor(() => expect(screen.getByText(/"command": "python"/i)).toBeInTheDocument());

    // Removed clutter assertions
    expect(screen.queryByText(/Drop Anything/i)).toBeNull();
    expect(screen.queryByText(/\.zip/i)).toBeNull();
    expect(screen.queryByText(/Choose Whole Folder/i)).toBeNull();
    expect(screen.queryByText(/Live Proxy/i)).toBeNull();
    expect(screen.queryByText(/PR Bot/i)).toBeNull();
    expect(screen.queryByText(/Groq Pool/i)).toBeNull();
    expect(screen.queryByText(/Gain-Share/i)).toBeNull();
    expect(screen.queryByText(/Simulate Decision Flip/i)).toBeNull();
    expect(screen.queryByText(/Render/i)).toBeNull();
  });
});
