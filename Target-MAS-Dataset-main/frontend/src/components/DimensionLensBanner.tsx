import React from 'react';
import type { ExperimentResultsResponse, WorkflowOverviewResponse } from '../types/workplace';
import type { DimensionViewMode } from '../store/workplaceStore';

interface DimensionLensBannerProps {
  activeDimension: DimensionViewMode;
  overview: WorkflowOverviewResponse | null;
  results: ExperimentResultsResponse | null;
}

export const DimensionLensBanner: React.FC<DimensionLensBannerProps> = ({
  activeDimension,
  overview,
}) => {
  if (activeDimension === 'all_combined' || activeDimension === 'baseline') {
    return null;
  }

  const approved = (overview?.approved_candidates || []).filter(
    (c) => (c.optimization_type || c.dimension) === activeDimension
  );
  const discovered = overview?.discovered_candidates_by_dimension?.[activeDimension] || [];
  const cands = approved.length > 0 ? approved : discovered;

  if (cands.length === 0) {
    return null;
  }

  const summaryText = cands
    .map((c) => {
      const agents = Array.isArray(c.target_agents) && c.target_agents.length > 0
        ? c.target_agents.join(', ')
        : 'workflow';
      return `${c.title || agents} (${agents})`;
    })
    .join(' • ');

  return (
    <div
      className="pixel-panel-inset mono"
      style={{
        padding: '8px 12px',
        fontSize: 11,
        color: 'var(--ink-espresso)',
      }}
    >
      {summaryText}
    </div>
  );
};
