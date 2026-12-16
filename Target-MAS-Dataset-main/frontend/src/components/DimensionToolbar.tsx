import React from 'react';
import { Columns, Layers, Cpu, Scissors, FileText, GitMerge, History, Zap, Filter } from 'lucide-react';
import type { DimensionViewMode } from '../store/workplaceStore';

interface DimensionToolbarProps {
  activeDimension: DimensionViewMode;
  comparisonMode: boolean;
  dimensionCounts?: Record<string, number>;
  onSelectDimension: (dim: DimensionViewMode) => void;
  onToggleComparison: (enabled: boolean) => void;
}

const OPTIMIZATION_LENSES: { id: DimensionViewMode; label: string; icon: React.ReactNode }[] = [
  { id: 'communication_data_handoff', label: 'Data Handoff', icon: <FileText size={14} /> },
  { id: 'workflow_parallelization', label: 'Parallelization', icon: <Columns size={14} /> },
  { id: 'model_selection', label: 'Model Routing', icon: <Cpu size={14} /> },
  { id: 'agent_consolidation', label: 'Consolidation', icon: <GitMerge size={14} /> },
  { id: 'prompt_optimization', label: 'Prompts', icon: <Scissors size={14} /> },
  { id: 'caching', label: 'Caching', icon: <Zap size={14} /> },
  { id: 'context_bloat', label: 'Context Bloat', icon: <Filter size={14} /> },
];

export const DimensionToolbar: React.FC<DimensionToolbarProps> = ({
  activeDimension,
  comparisonMode,
  dimensionCounts = {},
  onSelectDimension,
  onToggleComparison,
}) => {
  const activeLenses = OPTIMIZATION_LENSES.filter((lens) => (dimensionCounts[lens.id] ?? 0) > 0);

  return (
    <div
      className="pixel-panel"
      style={{
        padding: '10px 12px',
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 10,
      }}
    >
      <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, alignItems: 'center' }}>
        <button
          type="button"
          onClick={() => onSelectDimension('all_combined')}
          className={`pixel-btn ${activeDimension === 'all_combined' ? 'pixel-btn-primary' : ''}`}
          style={{ padding: '6px 10px', fontSize: 12 }}
        >
          <Layers size={14} />
          All Changes
        </button>

        <button
          type="button"
          onClick={() => onSelectDimension('baseline')}
          className={`pixel-btn ${activeDimension === 'baseline' ? 'pixel-btn-primary' : ''}`}
          style={{ padding: '6px 10px', fontSize: 12 }}
        >
          <History size={14} />
          Original
        </button>

        {activeLenses.map((btn) => {
          const active = activeDimension === btn.id;
          const count = dimensionCounts[btn.id] ?? 0;
          return (
            <button
              key={btn.id}
              type="button"
              onClick={() => onSelectDimension(btn.id)}
              className={`pixel-btn ${active ? 'pixel-btn-primary' : ''}`}
              style={{ padding: '6px 10px', fontSize: 12 }}
            >
              {btn.icon}
              {btn.label} ({count})
            </button>
          );
        })}
      </div>

      <button
        type="button"
        onClick={() => onToggleComparison(!comparisonMode)}
        className={`pixel-btn ${comparisonMode ? 'pixel-btn-amber' : ''}`}
        style={{ padding: '6px 11px', fontSize: 12 }}
      >
        <Columns size={14} />
        {comparisonMode ? 'Exit Comparison' : 'Compare Before / After'}
      </button>
    </div>
  );
};
