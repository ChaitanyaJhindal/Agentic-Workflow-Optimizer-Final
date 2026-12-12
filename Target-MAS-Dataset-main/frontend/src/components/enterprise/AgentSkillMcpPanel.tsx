import React, { useEffect, useState } from 'react';
import { Bot, Copy, Download, ShieldCheck, ArrowRight } from 'lucide-react';
import { isStaticDemoMode } from '../../services/staticMode';
import { enterpriseFetch } from '../../services/apiConfig';
import type { SkillBundleResponse, VerifyGateResult } from '../../types/enterprise';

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
  cli_commands: ['awo mcp', 'awo drop ./repo --diff'],
};

interface AgentSkillMcpPanelProps {
  onBusyChange?: (label: string | null) => void;
  onVerified?: (result: VerifyGateResult) => void;
  onViewOffice?: () => void;
}

export const AgentSkillMcpPanel: React.FC<AgentSkillMcpPanelProps> = ({
  onBusyChange,
  onVerified,
  onViewOffice,
}) => {
  const [bundle, setBundle] = useState<SkillBundleResponse>(FALLBACK_BUNDLE);
  const [mcpMode, setMcpMode] = useState<'remote' | 'local'>('remote');
  const [activeIde, setActiveIde] = useState<string>('antigravity');
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [baselineJson, setBaselineJson] = useState<string>('{"decision":"APPROVE","vendor":"Acme Corp","total":1420.5}');
  const [optimizedJson, setOptimizedJson] = useState<string>('{"decision":"APPROVE","vendor":"Acme Corp","total":1420.5,"summary":"clean"}');
  const [verifyRes, setVerifyRes] = useState<VerifyGateResult | null>(null);
  const [verifyBusy, setVerifyBusy] = useState<boolean>(false);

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

  const runVerifyGate = async (simulateFlip: boolean) => {
    if (isStaticDemoMode()) return;
    setVerifyBusy(true);
    onBusyChange?.('Running 4-Tier Gate Verification...');
    try {
      const optVal = simulateFlip
        ? '{"decision":"REJECT","vendor":"Acme Corp","total":1420.5}'
        : optimizedJson;
      if (simulateFlip) setOptimizedJson(optVal);
      const res = await enterpriseFetch('/api/v2/verify', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          workflow_id: 'byo_coding_agent_demo',
          candidate_ids: ['model_route_fast', 'prompt_compact'],
          samples: [
            {
              sample_id: 's_1',
              node_id: 'agent_step_1',
              baseline_output: baselineJson,
              optimized_output: optVal,
              baseline_latency_ms: 920,
              optimized_latency_ms: 410,
              baseline_cost_usd: 0.0024,
              optimized_cost_usd: 0.0004,
            },
          ],
        }),
      });
      if (res.ok) {
        const ver = (await res.json()) as VerifyGateResult;
        setVerifyRes(ver);
        onVerified?.(ver);
      }
    } finally {
      setVerifyBusy(false);
      onBusyChange?.(null);
    }
  };

  const activeConfigMap = mcpMode === 'remote' && bundle.remote_mcp_configs
    ? bundle.remote_mcp_configs
    : bundle.mcp_configs;
  const currentCfgJson = JSON.stringify(activeConfigMap?.[activeIde] ?? FALLBACK_BUNDLE.mcp_configs.antigravity, null, 2);
  const currentIdeMeta = IDE_TABS.find((t) => t.id === activeIde) ?? IDE_TABS[0];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 12 }}>
          <h2 className="pixel-title" style={{ fontSize: 12 }}>
            OPTION 2 — BRING YOUR OWN AI CODING AGENT (SKILL.md + MCP SERVER)
          </h2>
          <div style={{ display: 'flex', gap: 8 }}>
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
            { n: '1. Start Session', d: 'Calls awo_begin_optimization to receive step_token & local inspection steps' },
            { n: '2. Compact Observations', d: 'Read-only discovery & aggregated telemetry via awo_submit_observation' },
            { n: '3. Isolated Sandbox', d: 'Applies change_specs inside client sandbox while main repo stays untouched' },
            { n: '4. Verified Completion', d: 'Loops until COMPLETED, verified across waves & synced live into Office UI' },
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
            Remote Hosted MCP (Render — Zero Install)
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
            Local Stdio MCP (Private Machine)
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

      {/* Live 4-Tier Gate Tester */}
      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
          <h3 className="pixel-title" style={{ fontSize: 11 }}>
            <ShieldCheck size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            INTERACTIVE 4-TIER EQUIVALENCE GATE CHECKER
          </h3>
          <div style={{ display: 'flex', gap: 8 }}>
            <button
              type="button"
              className="pixel-btn"
              style={{ background: '#dff2e3', fontSize: 11 }}
              disabled={verifyBusy || isStaticDemoMode()}
              onClick={() => void runVerifyGate(false)}
            >
              Verify Candidate (Pass Gate)
            </button>
            <button
              type="button"
              className="pixel-btn"
              style={{ background: '#fadede', color: '#8f221d', fontSize: 11 }}
              disabled={verifyBusy || isStaticDemoMode()}
              onClick={() => void runVerifyGate(true)}
            >
              Simulate Decision Flip (Catch Regression)
            </button>
          </div>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(2, minmax(0, 1fr))', gap: 10 }}>
          <div>
            <div className="mono" style={{ fontSize: 11, fontWeight: 700, marginBottom: 4 }}>Baseline Output JSON</div>
            <textarea
              className="pixel-input mono"
              rows={3}
              style={{ width: '100%', fontSize: 11 }}
              value={baselineJson}
              onChange={(e) => setBaselineJson(e.target.value)}
            />
          </div>
          <div>
            <div className="mono" style={{ fontSize: 11, fontWeight: 700, marginBottom: 4 }}>Candidate Optimized Output JSON</div>
            <textarea
              className="pixel-input mono"
              rows={3}
              style={{ width: '100%', fontSize: 11 }}
              value={optimizedJson}
              onChange={(e) => setOptimizedJson(e.target.value)}
            />
          </div>
        </div>

        {verifyRes && (
          <div
            className="mono"
            style={{
              marginTop: 10,
              padding: 10,
              borderRadius: 4,
              fontSize: 11,
              background: verifyRes.passed ? 'var(--badge-pass-bg)' : 'var(--badge-fail-bg)',
              color: verifyRes.passed ? 'var(--badge-pass-fg)' : 'var(--badge-fail-fg)',
              border: '2px solid currentColor',
            }}
          >
            <strong>VERDICT: {verifyRes.passed ? 'PASSED — SAFE TO MERGE' : 'REJECTED — REGRESSION BLOCKED'}</strong>
            {' • '}
            Tier-0 Schema: {(verifyRes.tier0_syntax_schema_pass_rate * 100).toFixed(0)}% •{' '}
            Tier-1 Score: {verifyRes.tier1_structural_decision_score.toFixed(2)} •{' '}
            Decision Flips: {verifyRes.tier1_decision_flips} •{' '}
            Tier-2 Cosine: {verifyRes.tier2_semantic_cosine.toFixed(2)}
            {verifyRes.failures.length > 0 && (
              <div style={{ marginTop: 4 }}>Reason: {verifyRes.failures.join('; ')}</div>
            )}
            {onViewOffice && (
              <div style={{ marginTop: 8 }}>
                <button type="button" className="pixel-btn pixel-btn-primary" style={{ padding: '4px 10px', fontSize: 11 }} onClick={onViewOffice}>
                  Inspect Gate Verdict in Office &amp; Quality Lab →
                </button>
              </div>
            )}
          </div>
        )}
      </section>
    </div>
  );
};
