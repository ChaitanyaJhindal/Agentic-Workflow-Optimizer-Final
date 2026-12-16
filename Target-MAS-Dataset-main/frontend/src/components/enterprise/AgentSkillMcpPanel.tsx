import React, { useEffect, useState } from 'react';
import { Bot, Copy, Download, ArrowRight } from 'lucide-react';
import { isStaticDemoMode } from '../../services/staticMode';
import { enterpriseFetch } from '../../services/apiConfig';
import type { SkillBundleResponse } from '../../types/enterprise';

const IDE_TABS: { id: string; label: string; targetFile: string }[] = [
  { id: 'antigravity', label: 'Antigravity', targetFile: '.gemini/antigravity/mcp_config.json' },
  { id: 'cursor', label: 'Cursor', targetFile: '.cursor/mcp.json' },
  { id: 'claude_code', label: 'Claude Code', targetFile: '.mcp.json' },
  { id: 'windsurf', label: 'Windsurf', targetFile: '~/.codeium/windsurf/mcp_config.json' },
];

const FALLBACK_BUNDLE: SkillBundleResponse = {
  skill_name: 'awo-optimize',
  version: '2.1.0',
  repo_root: '.',
  python_executable: 'python',
  skill_markdown: '# AWO Closed-Loop Executor Protocol\nAttach via awo mcp and call awo_begin_optimization.',
  mcp_configs: {
    antigravity: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
    cursor: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
    claude_code: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
    windsurf: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
  },
  mcp_tools: [
    { name: 'awo_begin_optimization', role: 'Start stateful closed-loop optimization and get first local inspection instruction' },
    { name: 'awo_submit_observation', role: 'Submit compact local observation or sandbox verification results to receive next directive' },
    { name: 'awo_get_session_status', role: 'Inspect current phase and resume active optimization directive' },
    { name: 'awo_abort_session', role: 'Abort an optimization loop and clean up temporary sandbox state' },
    { name: 'awo_get_savings_report', role: 'SHA-256 verified savings & gain-share audit report' },
  ],
  cli_commands: ['awo mcp'],
};

interface AgentSkillMcpPanelProps {
  onViewOffice?: () => void;
}

export const AgentSkillMcpPanel: React.FC<AgentSkillMcpPanelProps> = ({
  onViewOffice,
}) => {
  const [bundle, setBundle] = useState<SkillBundleResponse>(FALLBACK_BUNDLE);
  const [mcpMode, setMcpMode] = useState<'remote' | 'local'>('remote');
  const [activeIde, setActiveIde] = useState<string>('antigravity');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  useEffect(() => {
    if (isStaticDemoMode()) return;
    void enterpriseFetch('/api/v2/skill')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d) setBundle(d as SkillBundleResponse);
      })
      .catch(() => {});
  }, []);

  const copyText = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1600);
  };

  const handleDownloadSkill = () => {
    const blob = new Blob([bundle.skill_markdown], { type: 'text/markdown;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'SKILL.md';
    a.click();
    URL.revokeObjectURL(url);
  };

  const activeConfigMap = mcpMode === 'remote' && bundle.remote_mcp_configs
    ? bundle.remote_mcp_configs
    : bundle.mcp_configs;
  const currentCfgJson = JSON.stringify(activeConfigMap?.[activeIde] ?? FALLBACK_BUNDLE.mcp_configs.antigravity, null, 2);
  const currentIdeMeta = IDE_TABS.find((t) => t.id === activeIde) ?? IDE_TABS[0];

  return (
    <section className="pixel-panel" style={{ padding: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
        <h2 className="pixel-title" style={{ fontSize: 12 }}>
          CONNECT YOUR CODING AGENT (MCP + SKILL.md)
        </h2>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '4px 10px', fontSize: 11 }}
            onClick={() => copyText('skill', bundle.skill_markdown)}
          >
            <Copy size={12} /> {copiedKey === 'skill' ? 'Copied SKILL.md!' : 'Copy SKILL.md'}
          </button>
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '4px 10px', fontSize: 11, background: '#e8b339' }}
            onClick={handleDownloadSkill}
          >
            <Download size={12} /> Download SKILL.md
          </button>
          {onViewOffice && (
            <button
              type="button"
              className="pixel-btn pixel-btn-primary"
              style={{ padding: '4px 10px', fontSize: 11 }}
              onClick={onViewOffice}
            >
              Open Office →
            </button>
          )}
        </div>
      </div>

      {/* 4-Step Instructor-Executor Loop Visual Diagram */}
      <div
        className="mono"
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(175px, 1fr))',
          gap: 8,
          marginBottom: 14,
          fontSize: 11,
        }}
      >
        {[
          { n: '1. Start Session', d: 'Starts an optimization session via MCP' },
          { n: '2. Inspect & Observe', d: 'Reads compact structure & telemetry locally' },
          { n: '3. Verify in Sandbox', d: 'Tests changes in an isolated sandbox' },
          { n: '4. Synced to Office', d: 'Streams verified results live into the Office' },
        ].map((s, i) => (
          <div
            key={s.n}
            style={{
              background: 'var(--bg-inset)',
              border: '2px solid var(--border-pixel)',
              borderRadius: 4,
              padding: 8,
            }}
          >
            <div style={{ fontWeight: 700, display: 'flex', alignItems: 'center', gap: 5 }}>
              <Bot size={13} color="#246a49" />
              <span>{s.n}</span>
              {i < 3 && <ArrowRight size={11} style={{ marginLeft: 'auto' }} />}
            </div>
            <div style={{ color: 'var(--ink-muted)', marginTop: 4, fontSize: 10 }}>{s.d}</div>
          </div>
        ))}
      </div>

      {/* Remote vs Local Transport Toggle */}
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 8, alignItems: 'center' }}>
        <button
          type="button"
          className="pixel-btn"
          style={{
            padding: '4px 10px',
            fontSize: 11,
            background: mcpMode === 'remote' ? '#246a49' : 'var(--bg-paper)',
            color: mcpMode === 'remote' ? '#faf6ea' : 'var(--ink-primary)',
          }}
          onClick={() => setMcpMode('remote')}
        >
          Remote Hosted MCP (Zero Install)
        </button>
        <button
          type="button"
          className="pixel-btn"
          style={{
            padding: '4px 10px',
            fontSize: 11,
            background: mcpMode === 'local' ? '#246a49' : 'var(--bg-paper)',
            color: mcpMode === 'local' ? '#faf6ea' : 'var(--ink-primary)',
          }}
          onClick={() => setMcpMode('local')}
        >
          Local Stdio MCP
        </button>
        {bundle.remote_mcp_url && mcpMode === 'remote' && (
          <span className="mono" style={{ fontSize: 11, color: '#1b5c3b' }}>
            Endpoint: <code>{bundle.remote_mcp_url}</code>
          </span>
        )}
      </div>

      {/* IDE Tabs */}
      <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 8 }}>
        {IDE_TABS.map((t) => {
          const active = activeIde === t.id;
          return (
            <button
              key={t.id}
              type="button"
              className="pixel-btn"
              style={{
                padding: '5px 10px',
                fontSize: 11,
                background: active ? '#1f3a2e' : 'var(--bg-paper)',
                color: active ? '#faf6ea' : 'var(--ink-primary)',
              }}
              onClick={() => setActiveIde(t.id)}
            >
              {t.label}
            </button>
          );
        })}
        <span className="mono" style={{ fontSize: 11, alignSelf: 'center', color: 'var(--ink-muted)', marginLeft: 4 }}>
          Paste into <code>{currentIdeMeta.targetFile}</code>
        </span>
        <button
          type="button"
          className="pixel-btn"
          style={{ marginLeft: 'auto', padding: '4px 10px', fontSize: 11 }}
          onClick={() => copyText('mcp', currentCfgJson)}
        >
          <Copy size={12} /> {copiedKey === 'mcp' ? 'Copied Config!' : 'Copy MCP Config'}
        </button>
      </div>

      <pre
        className="mono"
        style={{
          background: '#17231e',
          color: '#d8f3dc',
          padding: 10,
          fontSize: 11,
          borderRadius: 4,
          overflowX: 'auto',
          marginBottom: 10,
        }}
      >
        {currentCfgJson}
      </pre>

      {/* Exposed MCP Tools */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 6 }}>
        {bundle.mcp_tools.map((t) => (
          <div key={t.name} className="mono" style={{ fontSize: 11, background: 'var(--bg-inset)', padding: '6px 8px', borderRadius: 4 }}>
            <strong>{t.name}</strong>
            <div style={{ fontSize: 10, color: 'var(--ink-muted)' }}>{t.role}</div>
          </div>
        ))}
      </div>
    </section>
  );
};
