import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Play, Pause, SkipForward, RotateCcw } from 'lucide-react';
import { buildOfficeLayout, type OfficeLayoutModel } from './officeLayout';
import { OfficeSceneController } from './officeScene';
import type {
  AgentRuntimeTelemetry,
  ExperimentResultsResponse,
  WorkflowOverviewResponse,
} from '../types/workplace';
import type { DimensionViewMode } from '../store/workplaceStore';

const LENS_HUMAN_LABELS: Record<string, string> = {
  all_combined: 'All changes',
  baseline: 'Original',
  communication_data_handoff: 'Data Handoff',
  workflow_parallelization: 'Parallelization',
  model_selection: 'Model Routing',
  agent_consolidation: 'Consolidation',
  prompt_optimization: 'Prompts',
  caching: 'Caching',
  context_bloat: 'Context Bloat',
};

interface ReplayControlsProps {
  simPlaying: boolean;
  onPlay?: () => void;
  onPause?: () => void;
  onStep?: () => void;
  onReset?: () => void;
}

interface OfficeCanvasPaneProps {
  title: string;
  subtitle: string;
  layout: OfficeLayoutModel;
  selectedAgentId: string | null;
  isBaseline: boolean;
  onSelectAgent: (id: string) => void;
  replayControls?: ReplayControlsProps | null;
}

const OfficeCanvasPane: React.FC<OfficeCanvasPaneProps> = ({
  title,
  subtitle,
  layout,
  selectedAgentId,
  isBaseline,
  onSelectAgent,
  replayControls,
}) => {
  const hostRef = useRef<HTMLDivElement | null>(null);
  const controllerRef = useRef<OfficeSceneController | null>(null);
  const [webglError, setWebglError] = useState<string | null>(null);

  useEffect(() => {
    const el = hostRef.current;
    if (!el) return;
    const ctrl = new OfficeSceneController();
    controllerRef.current = ctrl;
    ctrl.mount(el, layout.width, layout.height).catch((err) => {
      setWebglError(err?.message || 'Pixi canvas initialization unavailable');
    });
    return () => {
      ctrl.destroy();
      controllerRef.current = null;
    };
  }, [layout.width, layout.height]);

  useEffect(() => {
    controllerRef.current?.renderLayout(layout, selectedAgentId, isBaseline, onSelectAgent);
  }, [layout, selectedAgentId, isBaseline, onSelectAgent]);

  return (
    <div className="pixel-panel" style={{ overflow: 'hidden' }}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          padding: '8px 12px',
          borderBottom: '2px solid var(--border-pixel)',
          background: isBaseline ? 'var(--bg-inset)' : '#dce8dc',
          gap: 8,
          flexWrap: 'wrap',
        }}
      >
        <div>
          <div className="pixel-title" style={{ fontSize: '10px' }}>
            {title}
          </div>
          <div className="mono" style={{ fontSize: '11px', color: 'var(--ink-muted)', marginTop: 2 }}>
            {subtitle}
          </div>
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
          {replayControls && (
            <>
              <button
                type="button"
                className="pixel-btn"
                style={{ padding: '3px 7px', fontSize: 10 }}
                onClick={replayControls.simPlaying ? replayControls.onPause : replayControls.onPlay}
                title={replayControls.simPlaying ? 'Pause trace replay' : 'Replay recorded trace'}
              >
                {replayControls.simPlaying ? <Pause size={11} /> : <Play size={11} />}
                {replayControls.simPlaying ? 'Pause' : 'Replay'}
              </button>
              <button
                type="button"
                className="pixel-btn"
                style={{ padding: '3px 6px', fontSize: 10 }}
                onClick={replayControls.onStep}
                title="Step replay"
              >
                <SkipForward size={11} />
              </button>
              <button
                type="button"
                className="pixel-btn"
                style={{ padding: '3px 6px', fontSize: 10 }}
                onClick={replayControls.onReset}
                title="Reset replay"
              >
                <RotateCcw size={11} />
              </button>
            </>
          )}
          <span className={`pixel-badge ${isBaseline ? 'pixel-badge-warn' : 'pixel-badge-pass'}`}>
            {isBaseline ? 'ORIGINAL' : 'OPTIMIZED'}
          </span>
        </div>
      </div>

      {webglError ? (
        <div style={{ padding: 16 }}>
          <div className="pixel-badge pixel-badge-warn">Office Layout View</div>
          <div
            style={{
              display: 'grid',
              gridTemplateColumns: 'repeat(auto-fill, minmax(170px, 1fr))',
              gap: 10,
              marginTop: 12,
            }}
          >
            {layout.desks.map((d) => (
              <button
                key={d.agent.agent_id}
                type="button"
                onClick={() => onSelectAgent(d.agent.agent_id)}
                className="pixel-panel-inset"
                style={{
                  padding: 10,
                  textAlign: 'left',
                  cursor: 'pointer',
                  borderColor:
                    d.agent.agent_id === selectedAgentId ? 'var(--accent-amber)' : 'var(--border-pixel)',
                }}
              >
                <div style={{ fontWeight: 700, fontSize: 13 }}>{d.agent.agent_name}</div>
                <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                  {d.modelAssigned}
                </div>
              </button>
            ))}
          </div>
        </div>
      ) : (
        <div ref={hostRef} className="office-canvas-container" style={{ width: '100%' }} />
      )}
    </div>
  );
};

interface OfficeCanvasProps {
  overview: WorkflowOverviewResponse | null;
  results: ExperimentResultsResponse | null;
  telemetry: Record<string, AgentRuntimeTelemetry>;
  activeDimension: DimensionViewMode;
  comparisonMode: boolean;
  selectedAgentId: string | null;
  onSelectAgent: (agentId: string) => void;
  replayTraces?: Record<string, any>[];
  simPlaying?: boolean;
  onPlayReplay?: () => void;
  onPauseReplay?: () => void;
  onStepReplay?: () => void;
  onResetReplay?: () => void;
}

export const OfficeCanvas: React.FC<OfficeCanvasProps> = ({
  overview,
  results,
  telemetry,
  activeDimension,
  comparisonMode,
  selectedAgentId,
  onSelectAgent,
  replayTraces = [],
  simPlaying = false,
  onPlayReplay,
  onPauseReplay,
  onStepReplay,
  onResetReplay,
}) => {
  const baselineLayout = useMemo(
    () =>
      buildOfficeLayout({
        overview,
        results,
        telemetry,
        activeDimension: 'baseline',
        side: 'baseline',
      }),
    [overview, results, telemetry]
  );

  const optimizedLayout = useMemo(
    () =>
      buildOfficeLayout({
        overview,
        results,
        telemetry,
        activeDimension,
        side: activeDimension === 'baseline' ? 'baseline' : 'optimized',
      }),
    [overview, results, telemetry, activeDimension]
  );

  const traceCount = overview?.historical_baseline?.matched_input_count ?? 0;
  const baselineSub = traceCount > 0
    ? `${baselineLayout.desks.length} agents • ${traceCount} traces`
    : `${baselineLayout.desks.length} agents`;
  const lensLabel = LENS_HUMAN_LABELS[activeDimension] || activeDimension.replace(/_/g, ' ');
  const replayControls = replayTraces.length > 0 && onPlayReplay
    ? {
        simPlaying,
        onPlay: onPlayReplay,
        onPause: onPauseReplay,
        onStep: onStepReplay,
        onReset: onResetReplay,
      }
    : null;

  if (comparisonMode) {
    return (
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(430px, 1fr))',
          gap: 14,
        }}
      >
        <OfficeCanvasPane
          title="Original Architecture"
          subtitle={baselineSub}
          layout={baselineLayout}
          selectedAgentId={selectedAgentId}
          isBaseline={true}
          onSelectAgent={onSelectAgent}
        />
        <OfficeCanvasPane
          title="Optimized Architecture"
          subtitle={`View: ${lensLabel}`}
          layout={optimizedLayout}
          selectedAgentId={selectedAgentId}
          isBaseline={false}
          onSelectAgent={onSelectAgent}
          replayControls={replayControls}
        />
      </div>
    );
  }

  const singleIsBaseline = activeDimension === 'baseline';
  return (
    <OfficeCanvasPane
      title={singleIsBaseline ? 'Original Architecture' : 'Optimized Architecture'}
      subtitle={singleIsBaseline ? baselineSub : `View: ${lensLabel} • click any desk to inspect`}
      layout={singleIsBaseline ? baselineLayout : optimizedLayout}
      selectedAgentId={selectedAgentId}
      isBaseline={singleIsBaseline}
      onSelectAgent={onSelectAgent}
      replayControls={replayControls}
    />
  );
};
