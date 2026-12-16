import React, { useEffect, useState } from 'react';
import { Copy, Download, Terminal } from 'lucide-react';
import { isStaticDemoMode } from '../../services/staticMode';
import { enterpriseFetch } from '../../services/apiConfig';
import type { SkillBundleResponse } from '../../types/enterprise';

const IDE_TABS: { id: string; label: string; targetFile: string; skillPath: string }[] = [
  {
    id: 'antigravity',
    label: 'Antigravity',
    targetFile: '~/.gemini/antigravity/mcp_config.json',
    skillPath: '~/.gemini/config/skills/awo-optimize/SKILL.md',
  },
  {
    id: 'cursor',
    label: 'Cursor',
    targetFile: '.cursor/mcp.json',
    skillPath: '.cursor/rules/awo-optimize.mdc',
  },
  {
    id: 'claude_code',
    label: 'Claude Code',
    targetFile: '.mcp.json',
    skillPath: '.claude/skills/awo-optimize/SKILL.md',
  },
  {
    id: 'windsurf',
    label: 'Windsurf',
    targetFile: '~/.codeium/windsurf/mcp_config.json',
    skillPath: '.windsurf/skills/awo-optimize/SKILL.md',
  },
];

const RUN_PROMPT = 'Use the awo-optimize skill to optimize this agentic workflow and verify equivalence.';

const FALLBACK_BUNDLE: SkillBundleResponse = {
  skill_name: 'awo-optimize',
  version: '2.1.0',
  repo_root: '.',
  python_executable: 'python',
  skill_markdown: '# AWO Optimization Skill\nRun AWO via MCP against the active repository.',
  mcp_configs: {
    antigravity: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
    cursor: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
    claude_code: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
    windsurf: { mcpServers: { 'awo-optimizer': { command: 'python', args: ['-m', 'awo', 'mcp'] } } },
  },
  mcp_tools: [],
  cli_commands: ['awo mcp'],
};

interface AgentSkillMcpPanelProps {
  hasSession?: boolean;
  onViewOffice?: () => void;
}

export const AgentSkillMcpPanel: React.FC<AgentSkillMcpPanelProps> = ({
  hasSession = false,
  onViewOffice,
}) => {
  const [bundle, setBundle] = useState<SkillBundleResponse>(FALLBACK_BUNDLE);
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

  const currentIdeMeta = IDE_TABS.find((t) => t.id === activeIde) ?? IDE_TABS[0];
  const hostedConfig = bundle.remote_mcp_configs?.[activeIde] ?? bundle.mcp_configs?.[activeIde] ?? FALLBACK_BUNDLE.mcp_configs.antigravity;
  const localConfig = bundle.mcp_configs?.[activeIde] ?? FALLBACK_BUNDLE.mcp_configs.antigravity;
  const hostedJson = JSON.stringify(hostedConfig, null, 2);
  const localJson = JSON.stringify(localConfig, null, 2);

  return (
    <section className="pixel-panel" style={{ padding: 16, display: 'flex', flexDirection: 'column', gap: 16 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <h2 className="pixel-title" style={{ fontSize: 12, margin: 0 }}>
            Connect Your Coding Agent
          </h2>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)', marginTop: 4 }}>
            Add the AWO MCP server and SKILL.md to your IDE, then run optimization locally in your repo.
          </div>
        </div>
        {hasSession && onViewOffice && (
          <button
            type="button"
            className="pixel-btn pixel-btn-primary"
            style={{ padding: '6px 12px', fontSize: 11 }}
            onClick={onViewOffice}
          >
            Open Office →
          </button>
        )}
      </div>

      {/* Step 1: Add MCP Server */}
      <div className="pixel-panel-inset" style={{ padding: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 8 }}>
          <strong className="mono" style={{ fontSize: 12 }}>
            Step 1 — Add MCP Server
          </strong>
          <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap' }}>
            {IDE_TABS.map((t) => {
              const active = activeIde === t.id;
              return (
                <button
                  key={t.id}
                  type="button"
                  className="pixel-btn"
                  style={{
                    padding: '4px 10px',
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
          </div>
        </div>

        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 6 }}>
          <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
            Paste into <code>{currentIdeMeta.targetFile}</code>
          </span>
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '4px 10px', fontSize: 11 }}
            onClick={() => copyText('mcp', hostedJson)}
          >
            <Copy size={12} /> {copiedKey === 'mcp' ? 'Copied JSON!' : 'Copy JSON'}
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
            margin: 0,
          }}
        >
          {hostedJson}
        </pre>

        <details style={{ marginTop: 8 }}>
          <summary className="mono" style={{ cursor: 'pointer', fontSize: 11, color: 'var(--ink-muted)' }}>
            Advanced: Run Local Stdio MCP
          </summary>
          <div style={{ marginTop: 8 }}>
            <div style={{ display: 'flex', justifyContent: 'flex-end', marginBottom: 6 }}>
              <button
                type="button"
                className="pixel-btn"
                style={{ padding: '4px 10px', fontSize: 11 }}
                onClick={() => copyText('local_mcp', localJson)}
              >
                <Copy size={12} /> {copiedKey === 'local_mcp' ? 'Copied Local JSON!' : 'Copy Local JSON'}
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
                margin: 0,
              }}
            >
              {localJson}
            </pre>
          </div>
        </details>
      </div>

      {/* Step 2: Add SKILL.md */}
      <div className="pixel-panel-inset" style={{ padding: 12, display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
        <div>
          <strong className="mono" style={{ fontSize: 12 }}>
            Step 2 — Add <code>SKILL.md</code>
          </strong>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)', marginTop: 3 }}>
            Save to <code>{currentIdeMeta.skillPath}</code>
          </div>
        </div>
        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '5px 10px', fontSize: 11 }}
            onClick={() => copyText('skill', bundle.skill_markdown)}
          >
            <Copy size={12} /> {copiedKey === 'skill' ? 'Copied SKILL.md!' : 'Copy SKILL.md'}
          </button>
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '5px 10px', fontSize: 11, background: '#e8b339' }}
            onClick={handleDownloadSkill}
          >
            <Download size={12} /> Download SKILL.md
          </button>
        </div>
      </div>

      {/* Step 3: Optimize Your Repo */}
      <div className="pixel-panel-inset" style={{ padding: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 6 }}>
          <strong className="mono" style={{ fontSize: 12, display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Terminal size={13} /> Step 3 — Optimize Your Repo
          </strong>
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '4px 10px', fontSize: 11 }}
            onClick={() => copyText('prompt', RUN_PROMPT)}
          >
            <Copy size={12} /> {copiedKey === 'prompt' ? 'Copied Prompt!' : 'Copy Prompt'}
          </button>
        </div>
        <div
          className="mono"
          style={{
            background: '#17231e',
            color: '#d8f3dc',
            padding: '8px 10px',
            borderRadius: 4,
            fontSize: 11,
          }}
        >
          {RUN_PROMPT}
        </div>
      </div>
    </section>
  );
};
