import React from 'react';
import { Building2, FileDiff, PlugZap, Trash2 } from 'lucide-react';
import { isStaticDemoMode } from '../services/staticMode';
import type { NavTab, WorkflowSummary } from '../types/workplace';

interface HeaderProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  workflows: WorkflowSummary[];
  selectedWorkflowId: string;
  onSelectWorkflow: (wfId: string) => void;
  onDeleteWorkflow?: (wfId: string) => void;
}

const TABS: { id: NavTab; label: string; icon: React.ReactNode }[] = [
  { id: 'enterprise', label: 'Connect', icon: <PlugZap size={15} /> },
  { id: 'office', label: 'Office', icon: <Building2 size={15} /> },
  { id: 'results', label: 'Results & Diffs', icon: <FileDiff size={15} /> },
];

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  onSelectTab,
  workflows,
  selectedWorkflowId,
  onSelectWorkflow,
  onDeleteWorkflow,
}) => {
  return (
    <header
      className="pixel-panel"
      style={{
        padding: '10px 16px',
        background: '#1f3a2e',
        color: '#faf6ea',
        display: 'flex',
        flexWrap: 'wrap',
        alignItems: 'center',
        justifyContent: 'space-between',
        gap: 12,
      }}
    >
      <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
        <div
          style={{
            width: 34,
            height: 34,
            background: '#d9822b',
            border: '3px solid #faf6ea',
            display: 'grid',
            placeItems: 'center',
            fontFamily: 'var(--font-pixel)',
            fontSize: 12,
            color: '#1f3a2e',
            fontWeight: 700,
          }}
        >
          AW
        </div>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <h1 className="pixel-title" style={{ fontSize: 13, color: '#faf6ea', margin: 0 }}>
            AWO
          </h1>
          {isStaticDemoMode() && (
            <span
              className="mono"
              style={{
                fontSize: 10,
                padding: '2px 7px',
                background: '#d9822b',
                color: '#1f3a2e',
                fontWeight: 700,
                borderRadius: 3,
              }}
            >
              DEMO
            </span>
          )}
        </div>
      </div>

      <nav style={{ display: 'flex', flexWrap: 'wrap', gap: 6 }}>
        {TABS.map((t) => {
          const active = activeTab === t.id;
          return (
            <button
              key={t.id}
              type="button"
              onClick={() => onSelectTab(t.id)}
              className="pixel-btn"
              style={{
                background: active ? '#e8b339' : '#2a4e3e',
                color: active ? '#1f3a2e' : '#faf6ea',
                borderColor: '#faf6ea',
                boxShadow: active ? '2px 2px 0 #0d1c15' : 'none',
                padding: '7px 12px',
              }}
            >
              {t.icon}
              {t.label}
            </button>
          );
        })}
      </nav>

      {workflows.length > 0 && (
        <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
          <label className="mono" style={{ fontSize: 11, display: 'flex', alignItems: 'center', gap: 6 }}>
            <span>Workflow:</span>
            <select
              aria-label="Analyzed Codebase"
              className="pixel-select"
              value={selectedWorkflowId}
              onChange={(e) => onSelectWorkflow(e.target.value)}
              style={{ fontSize: 12, padding: '5px 8px', maxWidth: 260 }}
            >
              {workflows.map((wf) => (
                <option key={wf.workflow_id} value={wf.workflow_id}>
                  {wf.workflow_name} ({wf.agent_count} agents)
                </option>
              ))}
            </select>
          </label>

          {selectedWorkflowId && onDeleteWorkflow && (
            <button
              type="button"
              onClick={() => onDeleteWorkflow(selectedWorkflowId)}
              title="Remove session"
              aria-label="Delete Current Session"
              className="pixel-btn"
              style={{ padding: '6px 8px', background: '#2a4e3e', color: '#faf6ea', borderColor: '#faf6ea' }}
            >
              <Trash2 size={14} />
            </button>
          )}
        </div>
      )}
    </header>
  );
};
