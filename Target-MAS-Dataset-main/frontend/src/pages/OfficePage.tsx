import React from 'react';
import { ArrowRight, PlugZap } from 'lucide-react';
import { DimensionToolbar } from '../components/DimensionToolbar';
import { DimensionLensBanner } from '../components/DimensionLensBanner';
import { AgentInspector } from '../components/AgentInspector';
import { OfficeCanvas } from '../office/OfficeCanvas';
import { useWorkplaceStore } from '../store/workplaceStore';

export const OfficePage: React.FC = () => {
  const {
    overview,
    baseline,
    activeSessionBundle,
    activeExperimentResults,
    agentTelemetry,
    activeDimension,
    comparisonMode,
    selectedAgentId,
    simPlaying,
    setActiveDimension,
    setComparisonMode,
    setSelectedAgentId,
    setActiveTab,
    startTraceSimulation,
    pauseTraceSimulation,
    stepTraceSimulation,
    resetTraceSimulation,
  } = useWorkplaceStore();

  if (!overview) {
    return (
      <section className="pixel-panel" style={{ padding: 20 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <div>
            <div className="pixel-title" style={{ fontSize: 13 }}>
              No Workflow Synced Yet
            </div>
            <div className="mono" style={{ fontSize: 12, color: 'var(--ink-muted)', marginTop: 6 }}>
              Connect your IDE via MCP + SKILL.md to map your agents into the 2D Office.
            </div>
          </div>
          <button
            type="button"
            className="pixel-btn pixel-btn-primary"
            style={{ padding: '8px 14px', fontSize: 12 }}
            onClick={() => setActiveTab('enterprise')}
          >
            <PlugZap size={14} /> Connect Coding Agent <ArrowRight size={14} />
          </button>
        </div>
      </section>
    );
  }

  const agents = overview.agents ?? [];
  const selectedAgent = agents.find((a) => a.agent_id === selectedAgentId) ?? agents[0] ?? null;
  const selectedTelemetry = selectedAgent ? agentTelemetry[selectedAgent.agent_id] ?? null : null;

  const byDim = overview.discovered_candidates_by_dimension || {};
  const dimensionCounts: Record<string, number> = {};
  for (const [dim, list] of Object.entries(byDim)) {
    if (Array.isArray(list) && list.length > 0) {
      dimensionCounts[dim] = list.length;
    }
  }
  const effectiveDimension =
    activeDimension !== 'all_combined' &&
    activeDimension !== 'baseline' &&
    (dimensionCounts[activeDimension] ?? 0) === 0
      ? 'all_combined'
      : activeDimension;

  const summary = activeSessionBundle?.summary;
  const rawFrameworks = (summary?.frameworks_detected ?? []).filter((f) => f && f !== 'dynamic-ir');
  const estSavings = summary?.estimated_monthly_savings_usd ?? 0;
  const candidateCount = summary?.candidate_count ?? 0;
  const diffCount = activeSessionBundle?.diffs?.length ?? 0;
  const isMeasured = summary?.telemetry_mode === 'measured';

  const ver = activeSessionBundle?.verification;
  const hasVer = Boolean(ver && 'passed' in ver);
  const verPassed = Boolean(ver?.passed);
  const decisionFlips = Number(ver?.tier1_decision_flips ?? summary?.decision_flips ?? 0);

  const realTraces = baseline?.traces || [];

  const selectedCandidates = selectedAgent
    ? Object.values(byDim)
        .flat()
        .filter((c) => Array.isArray(c.target_agents) && c.target_agents.includes(selectedAgent.agent_id))
    : [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Slim 3-Card Summary Strip */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 10 }}>
        <div className="pixel-panel" style={{ padding: '10px 12px' }}>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
            WORKFLOW
          </div>
          <div style={{ fontWeight: 700, fontSize: 15, marginTop: 2 }}>{overview.workflow_name}</div>
          <div className="mono" style={{ fontSize: 11, color: 'var(--accent-forest)', marginTop: 2 }}>
            {agents.length} agent{agents.length === 1 ? '' : 's'}
            {rawFrameworks.length > 0 ? ` • ${rawFrameworks.join(', ')}` : ''}
          </div>
        </div>

        <div className="pixel-panel" style={{ padding: '10px 12px' }}>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)', display: 'flex', justifyContent: 'space-between' }}>
            <span>ESTIMATED SAVINGS</span>
            <span className={`pixel-badge ${isMeasured ? 'pixel-badge-pass' : 'pixel-badge-unavail'}`} style={{ fontSize: 9, padding: '1px 5px' }}>
              {isMeasured ? 'Measured' : 'Static Estimate'}
            </span>
          </div>
          <div style={{ fontWeight: 700, fontSize: 15, marginTop: 2, color: 'var(--accent-forest)' }}>
            ${Number(estSavings).toFixed(2)}/mo
          </div>
          <div className="mono" style={{ fontSize: 11, marginTop: 2 }}>
            {candidateCount} optimization{candidateCount === 1 ? '' : 's'} • {diffCount} patch{diffCount === 1 ? '' : 'es'}
          </div>
        </div>

        <div className="pixel-panel" style={{ padding: '10px 12px' }}>
          <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
            VERIFICATION
          </div>
          <div style={{ fontWeight: 700, fontSize: 15, marginTop: 2 }}>
            <span
              style={{
                color: hasVer
                  ? verPassed
                    ? 'var(--badge-pass-fg)'
                    : 'var(--badge-fail-fg)'
                  : 'var(--ink-muted)',
              }}
            >
              {hasVer ? (verPassed ? 'Passed' : 'Failed') : 'Pending'}
            </span>
          </div>
          <div className="mono" style={{ fontSize: 11, marginTop: 2 }}>
            {hasVer
              ? `${decisionFlips} decision flip${decisionFlips === 1 ? '' : 's'}`
              : 'Run verification in your IDE'}
          </div>
        </div>
      </div>

      {/* Dynamic Lens Toolbar (Only Active Lenses Shown) */}
      <DimensionToolbar
        activeDimension={effectiveDimension}
        comparisonMode={comparisonMode}
        dimensionCounts={dimensionCounts}
        onSelectDimension={setActiveDimension}
        onToggleComparison={setComparisonMode}
      />

      <DimensionLensBanner
        activeDimension={effectiveDimension}
        overview={overview}
        results={activeExperimentResults}
      />

      {/* 2D Pixel Office Canvas + Per-Agent Inspector */}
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
          activeDimension={effectiveDimension}
          comparisonMode={comparisonMode}
          selectedAgentId={selectedAgent?.agent_id ?? null}
          onSelectAgent={setSelectedAgentId}
          replayTraces={realTraces}
          simPlaying={simPlaying}
          onPlayReplay={startTraceSimulation}
          onPauseReplay={pauseTraceSimulation}
          onStepReplay={stepTraceSimulation}
          onResetReplay={resetTraceSimulation}
        />

        <AgentInspector
          agent={selectedAgent}
          telemetry={selectedTelemetry}
          candidates={selectedCandidates}
          diffs={activeSessionBundle?.diffs}
        />
      </div>
    </div>
  );
};
