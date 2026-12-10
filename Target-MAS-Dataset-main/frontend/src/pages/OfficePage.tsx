import React from 'react';
import { UploadCloud, Bot, Globe, Radio, Sparkles, ArrowRight } from 'lucide-react';
import { DimensionToolbar } from '../components/DimensionToolbar';
import { DimensionLensBanner } from '../components/DimensionLensBanner';
import { TraceSimulationBar } from '../components/TraceSimulationBar';
import { AgentInspector } from '../components/AgentInspector';
import { ActivityFeed } from '../components/ActivityFeed';
import { OfficeCanvas } from '../office/OfficeCanvas';
import { buildOfficeLayout } from '../office/officeLayout';
import { buildSimulationWaves } from '../store/traceSimulator';
import { useWorkplaceStore } from '../store/workplaceStore';

export const OfficePage: React.FC = () => {
  const {
    overview,
    baseline,
    activeSessionBundle,
    activeExperimentId,
    activeExperimentResults,
    events,
    agentTelemetry,
    activeDimension,
    comparisonMode,
    selectedAgentId,
    wsConnected,
    simPlaying,
    simTraceIndex,
    simStepIndex,
    setActiveDimension,
    setComparisonMode,
    setSelectedAgentId,
    openConnectOption,
    startTraceSimulation,
    pauseTraceSimulation,
    stepTraceSimulation,
    resetTraceSimulation,
    selectSimTraceIndex,
  } = useWorkplaceStore();

  if (!overview) {
    return (
      <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
        <section className="pixel-panel" style={{ padding: 20 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
            <div>
              <div className="pixel-title" style={{ fontSize: 13, display: 'flex', alignItems: 'center', gap: 8 }}>
                <Sparkles size={16} color="#246a49" />
                DYNAMIC AGENTIC OFFICE — READY FOR ANY CODEBASE OR LIVE STREAM
              </div>
              <div className="mono" style={{ fontSize: 12, color: 'var(--ink-muted)', marginTop: 6 }}>
                Zero hardcoded workflows loaded. Connect any repo, folder, `.zip`, trace file, AI coding agent (`SKILL.md` + MCP),
                or 1-line OpenAI/Groq proxy stream — desks, dependencies, lenses &amp; animations spawn automatically in real time.
              </div>
            </div>
            <span className={`pixel-badge ${wsConnected ? 'pixel-badge-pass' : 'pixel-badge-unavail'}`}>
              <Radio size={12} /> {wsConnected ? 'WS STREAM LIVE' : 'STANDBY'}
            </span>
          </div>

          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12, marginTop: 16 }}>
            <button
              type="button"
              className="pixel-panel-inset"
              onClick={() => openConnectOption('drop')}
              style={{ padding: 14, textAlign: 'left', cursor: 'pointer', display: 'flex', flexDirection: 'column', gap: 8 }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <UploadCloud size={20} color="#246a49" />
                <ArrowRight size={14} color="#246a49" />
              </div>
              <div className="pixel-title" style={{ fontSize: 11 }}>1. Drop Anything (Repo / ZIP / Traces)</div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                Drag any Python, TS/JS, Go, Java, Rust, `.ipynb`, YAML/Markdown prompts, or CSV/JSONL/OTel traces.
              </div>
            </button>

            <button
              type="button"
              className="pixel-panel-inset"
              onClick={() => openConnectOption('skill_mcp')}
              style={{ padding: 14, textAlign: 'left', cursor: 'pointer', display: 'flex', flexDirection: 'column', gap: 8 }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <Bot size={20} color="#3b5e8c" />
                <ArrowRight size={14} color="#3b5e8c" />
              </div>
              <div className="pixel-title" style={{ fontSize: 11 }}>2. Connect Coding Agent (SKILL + MCP)</div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                Attach Antigravity / Cursor / Claude Code to `awo_scan_repo` + `awo_optimize_anything` — code syncs live here.
              </div>
            </button>

            <button
              type="button"
              className="pixel-panel-inset"
              onClick={() => openConnectOption('proxy_pr')}
              style={{ padding: 14, textAlign: 'left', cursor: 'pointer', display: 'flex', flexDirection: 'column', gap: 8 }}
            >
              <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between' }}>
                <Globe size={20} color="#d9822b" />
                <ArrowRight size={14} color="#d9822b" />
              </div>
              <div className="pixel-title" style={{ fontSize: 11 }}>3. 1-Line Live Proxy &amp; PR Bot</div>
              <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                Point OpenAI/Groq `base_url` to `/api/v2/proxy/v1` or run PR linter — live calls spawn desks &amp; savings here.
              </div>
            </button>
          </div>
        </section>

        {events.length > 0 && (
          <ActivityFeed events={events} wsConnected={wsConnected} activeExperimentId={activeExperimentId} />
        )}
      </div>
    );
  }

  const agents = overview.agents ?? [];
  const selectedAgent = agents.find((a) => a.agent_id === selectedAgentId) ?? null;
  const selectedTelemetry = selectedAgentId ? agentTelemetry[selectedAgentId] ?? null : null;

  const derivedLayout = buildOfficeLayout({
    overview,
    results: activeExperimentResults,
    telemetry: agentTelemetry,
    activeDimension,
    side: activeDimension === 'baseline' ? 'baseline' : 'optimized',
  });

  const baselineMeanLatency =
    baseline?.metrics?.workflow_mean_latency_seconds ??
    overview.historical_baseline?.metrics?.mean_latency_seconds;
  const baselineMeanTokens =
    baseline?.metrics?.workflow_mean_tokens ??
    overview.historical_baseline?.metrics?.mean_tokens;

  const sourceTag = (activeSessionBundle?.source || 'drop_ui').replace(/_ui|_api/g, '').toUpperCase();
  const frameworks = activeSessionBundle?.summary?.frameworks_detected?.join(', ') || 'dynamic-ir';
  const estSavings = activeSessionBundle?.summary?.estimated_monthly_savings_usd ?? 0;
  const diffCount = activeSessionBundle?.diffs?.length ?? 0;
  const hasVer = Boolean(activeSessionBundle?.verification && 'passed' in activeSessionBundle.verification);
  const verPassed = Boolean(activeSessionBundle?.verification?.passed);

  const selectedCandidates = selectedAgent
    ? Object.values(overview.discovered_candidates_by_dimension || {})
        .flat()
        .filter((c) => Array.isArray(c.target_agents) && c.target_agents.includes(selectedAgent.agent_id))
    : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Top KPI & Integrity Strip */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 10 }}>
        <div className="pixel-panel" style={{ padding: '10px 12px' }}>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)', display: 'flex', justifyContent: 'space-between' }}>
            <span>ACTIVE CODEBASE</span>
            <span className="pixel-badge pixel-badge-pass" style={{ fontSize: 9, padding: '1px 5px' }}>{sourceTag}</span>
          </div>
          <div style={{ fontWeight: 700, fontSize: 15, marginTop: 2 }}>{overview.workflow_name}</div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--accent-forest)' }}>
            {agents.length} agent(s) • {overview.baseline_model || '-'} • {frameworks}
          </div>
        </div>

        <div className="pixel-panel" style={{ padding: '10px 12px' }}>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>TELEMETRY &amp; TRACES</div>
          <div style={{ fontWeight: 700, fontSize: 15, marginTop: 2 }}>
            {baseline?.matched_input_count
              ? `${baseline.matched_input_count} recorded trace(s)`
              : 'Static IR Graph Scan'}
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-espresso)' }}>
            {baselineMeanLatency != null ? `${Number(baselineMeanLatency).toFixed(2)}s` : 'N/A'} •{' '}
            {baselineMeanTokens != null ? `${Math.round(Number(baselineMeanTokens))} tok` : 'N/A'} • 0 Extra LLM Calls
          </div>
        </div>

        <div className="pixel-panel" style={{ padding: '10px 12px' }}>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>SAVINGS, PATCHES &amp; GATE</div>
          <div style={{ fontWeight: 700, fontSize: 15, marginTop: 2, color: 'var(--accent-forest)' }}>
            ${Number(estSavings).toFixed(2)}/mo est.
          </div>
          <div className="mono" style={{ fontSize: 11, marginTop: 2 }}>
            {activeSessionBundle?.summary?.candidate_count ?? 0} candidates • {diffCount} patch(es) •{' '}
            <strong>{hasVer ? (verPassed ? '4-TIER PASSED' : 'GATE REJECTED') : 'PROJECTED'}</strong>
          </div>
        </div>

        <div className="pixel-panel" style={{ padding: '10px 12px' }}>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>DIMENSION LENS ACTIVE</div>
          <div style={{ fontWeight: 700, fontSize: 14, marginTop: 2 }}>
            {activeDimension.replace(/_/g, ' ').toUpperCase()}
          </div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-espresso)' }}>
            {derivedLayout.parallelClusters.length} parallel group(s) •{' '}
            {derivedLayout.handoffEdges.filter((e) => e.removedFields.length > 0).length} pruned edge(s)
          </div>
        </div>
      </div>

      {/* Interactive 6-Dimension Optimization Lens & Before/After Toggle */}
      <DimensionToolbar
        activeDimension={activeDimension}
        comparisonMode={comparisonMode}
        onSelectDimension={setActiveDimension}
        onToggleComparison={setComparisonMode}
      />

      <DimensionLensBanner
        activeDimension={activeDimension}
        overview={overview}
        results={activeExperimentResults}
      />

      <TraceSimulationBar
        replayList={
          (baseline?.traces && baseline.traces.length > 0 ? baseline.traces : baseline?.replay_traces) || []
        }
        waveCount={overview ? buildSimulationWaves(overview, activeDimension).length : 0}
        simPlaying={simPlaying}
        simTraceIndex={simTraceIndex}
        simStepIndex={simStepIndex}
        onSelectTrace={selectSimTraceIndex}
        onPlay={startTraceSimulation}
        onPause={pauseTraceSimulation}
        onStep={stepTraceSimulation}
        onReset={resetTraceSimulation}
      />

      {/* Office Canvas + Inspector Sidebar */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: comparisonMode ? '1fr' : 'minmax(0, 2.2fr) minmax(300px, 1fr)',
          gap: 14,
          alignItems: 'start',
        }}
      >
        <OfficeCanvas
          overview={overview}
          results={activeExperimentResults}
          telemetry={agentTelemetry}
          activeDimension={activeDimension}
          comparisonMode={comparisonMode}
          selectedAgentId={selectedAgentId}
          onSelectAgent={setSelectedAgentId}
        />

        <div
          style={{
            display: 'grid',
            gridTemplateColumns: comparisonMode ? 'repeat(auto-fit, minmax(300px, 1fr))' : '1fr',
            gap: 14,
          }}
        >
          <AgentInspector
            agent={selectedAgent}
            telemetry={selectedTelemetry}
            candidates={selectedCandidates}
            diffs={activeSessionBundle?.diffs}
          />
          <ActivityFeed
            events={events}
            wsConnected={wsConnected}
            activeExperimentId={activeExperimentId}
          />
        </div>
      </div>
    </div>
  );
};
