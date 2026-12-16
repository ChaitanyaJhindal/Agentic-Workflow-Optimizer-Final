import React, { useState } from 'react';
import { User, Cpu, Clock, Coins, ArrowRight, Copy } from 'lucide-react';
import type { AgentProfile, AgentRuntimeTelemetry } from '../types/workplace';

interface AgentInspectorProps {
  agent: AgentProfile | null;
  telemetry: AgentRuntimeTelemetry | null;
  candidates?: Record<string, any>[];
  diffs?: { file_path: string; unified_diff: string }[];
}

function filterDiffsForAgent(
  diffs: { file_path: string; unified_diff: string }[],
  agent: AgentProfile
): { file_path: string; unified_diff: string }[] {
  const norm = (s: string) => s.replace(/\\/g, '/').replace(/^\.\//, '').toLowerCase();
  const src = agent.source_file ? norm(agent.source_file) : '';
  const srcBase = src.split('/').pop() || '';
  return diffs.filter((d) => {
    const fp = norm(d.file_path || '');
    if (src) {
      const fpBase = fp.split('/').pop() || '';
      if (fp === src || fp.endsWith(`/${src}`) || src.endsWith(`/${fp}`) || (srcBase && fpBase === srcBase)) {
        return true;
      }
    }
    const body = (d.unified_diff || '').toLowerCase();
    return Boolean(
      (agent.agent_id && body.includes(agent.agent_id.toLowerCase())) ||
        (agent.agent_name && agent.agent_name.length > 3 && body.includes(agent.agent_name.toLowerCase()))
    );
  });
}

export const AgentInspector: React.FC<AgentInspectorProps> = ({
  agent,
  telemetry,
  candidates = [],
  diffs = [],
}) => {
  const [copiedDiff, setCopiedDiff] = useState(false);

  if (!agent) {
    return (
      <div className="pixel-panel" style={{ padding: 14 }}>
        <div className="pixel-title" style={{ fontSize: '10px', marginBottom: 8 }}>
          Agent Inspector
        </div>
        <div className="mono" style={{ fontSize: 12, color: 'var(--ink-muted)' }}>
          Click any desk on the office floor to inspect its model, optimizations, and file diffs.
        </div>
      </div>
    );
  }

  const responsibilitiesList: string[] = Array.isArray(agent.responsibilities)
    ? agent.responsibilities
    : typeof agent.responsibilities === 'string' && String(agent.responsibilities).trim()
    ? [String(agent.responsibilities)]
    : [];
  const helpersList = Array.isArray(agent.helper_functions) ? agent.helper_functions : [];
  const agentDiffs = filterDiffsForAgent(diffs, agent);

  const modelCand = candidates.find(
    (c) => (c.dimension === 'model_selection' || c.optimization_type === 'model_selection') &&
      (c.recommended_model || c.supporting_evidence?.proposed_candidate_models?.length)
  );
  const recommendedModel =
    modelCand?.recommended_model ||
    modelCand?.supporting_evidence?.proposed_candidate_models?.[0] ||
    null;

  const activeLatency = telemetry?.latency_seconds ?? agent.historical_mean_latency_seconds ?? null;
  const activeTokens = telemetry?.tokens_used ?? agent.historical_mean_tokens ?? null;
  const activeCost = telemetry?.cost_usd ?? agent.historical_mean_cost_usd ?? null;
  const showStateBadge =
    telemetry?.state === 'working' ||
    telemetry?.state === 'parallel_working' ||
    telemetry?.state === 'failed' ||
    telemetry?.state === 'blocked';

  const copyAgentDiff = () => {
    void navigator.clipboard?.writeText(agentDiffs.map((d) => d.unified_diff).join('\n\n'));
    setCopiedDiff(true);
    setTimeout(() => setCopiedDiff(false), 1500);
  };

  return (
    <div className="pixel-panel" style={{ padding: 14 }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', gap: 8 }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <User size={16} />
          <div>
            <div style={{ fontWeight: 700, fontSize: 15 }}>{agent.agent_name}</div>
            <div className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
              {agent.role}
            </div>
            {agent.source_file && (
              <div className="mono" style={{ fontSize: 10, color: 'var(--accent-forest)', marginTop: 2 }}>
                {agent.source_file}
                {agent.start_line ? `:${agent.start_line}` : ''}
              </div>
            )}
          </div>
        </div>
        {showStateBadge && telemetry && (
          <span
            className={`pixel-badge ${
              telemetry.state === 'failed' || telemetry.state === 'blocked'
                ? 'pixel-badge-fail'
                : 'pixel-badge-warn'
            }`}
          >
            {telemetry.state}
          </span>
        )}
      </div>

      {/* Model Assignment */}
      <div className="pixel-panel-inset mono" style={{ padding: 10, marginTop: 10, fontSize: 11 }}>
        <div style={{ color: 'var(--ink-muted)', display: 'flex', alignItems: 'center', gap: 4 }}>
          <Cpu size={12} /> Model
        </div>
        <div style={{ fontWeight: 700, marginTop: 3, wordBreak: 'break-word' }}>
          {recommendedModel && recommendedModel !== agent.model ? (
            <span>
              {agent.model} <ArrowRight size={12} style={{ verticalAlign: 'middle' }} />{' '}
              <span style={{ color: 'var(--accent-forest)' }}>{recommendedModel}</span>
            </span>
          ) : (
            telemetry?.model_used || agent.model
          )}
        </div>

        {(activeLatency != null || activeTokens != null || activeCost != null) && (
          <div style={{ display: 'flex', flexWrap: 'wrap', gap: 12, marginTop: 8, paddingTop: 6, borderTop: '1px solid var(--border-pixel)' }}>
            {activeLatency != null && (
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Clock size={11} /> {Number(activeLatency).toFixed(2)}s
              </span>
            )}
            {activeTokens != null && (
              <span style={{ display: 'inline-flex', alignItems: 'center', gap: 4 }}>
                <Coins size={11} /> {Math.round(Number(activeTokens))} tok
              </span>
            )}
            {activeCost != null && activeCost > 0 && (
              <span>${(Number(activeCost) * 1000).toFixed(2)}/1k runs</span>
            )}
          </div>
        )}
      </div>

      {telemetry?.error_message && (
        <div
          className="pixel-badge pixel-badge-fail"
          style={{ marginTop: 10, width: '100%', justifyContent: 'flex-start' }}
        >
          Error: {telemetry.error_message}
        </div>
      )}

      {helpersList.length > 0 && (
        <div style={{ marginTop: 10, display: 'flex', flexWrap: 'wrap', gap: 6 }}>
          {helpersList.map((hf) => (
            <span key={hf} className="pixel-badge pixel-badge-unavail">
              fn: {hf}()
            </span>
          ))}
        </div>
      )}

      {candidates.length > 0 && (
        <div style={{ marginTop: 10 }}>
          <div style={{ fontWeight: 700, fontSize: 12, marginBottom: 4 }}>
            Applied Optimizations ({candidates.length})
          </div>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 5 }}>
            {candidates.slice(0, 6).map((c, idx) => {
              const pct = Math.round(Number(c.estimated_cost_reduction_pct || c.estimated_reduction_pct || 0));
              return (
                <div
                  key={c.candidate_id || idx}
                  className="pixel-panel-inset mono"
                  style={{ padding: '6px 8px', fontSize: 11, display: 'flex', justifyContent: 'space-between', gap: 6 }}
                >
                  <span>{c.title}</span>
                  {pct > 0 && (
                    <span className="pixel-badge pixel-badge-pass" style={{ flexShrink: 0 }}>
                      -{pct}%
                    </span>
                  )}
                </div>
              );
            })}
          </div>
        </div>
      )}

      {agentDiffs.length > 0 && (
        <div style={{ marginTop: 10 }}>
          <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 4 }}>
            <span style={{ fontWeight: 700, fontSize: 12 }}>
              Code Diff ({agentDiffs.length} file{agentDiffs.length === 1 ? '' : 's'})
            </span>
            <button type="button" className="pixel-btn" style={{ padding: '3px 7px', fontSize: 10 }} onClick={copyAgentDiff}>
              <Copy size={11} /> {copiedDiff ? 'Copied!' : 'Copy'}
            </button>
          </div>
          <pre
            className="pixel-panel-inset mono"
            style={{
              margin: 0,
              padding: 8,
              fontSize: 10,
              maxHeight: 160,
              overflow: 'auto',
              whiteSpace: 'pre-wrap',
            }}
          >
            {agentDiffs.map((d) => d.unified_diff).join('\n\n')}
          </pre>
        </div>
      )}

      {responsibilitiesList.length > 0 && (
        <div style={{ marginTop: 10, fontSize: 12 }}>
          <div style={{ fontWeight: 700, marginBottom: 4 }}>Responsibilities</div>
          <ul style={{ margin: 0, paddingLeft: 18 }}>
            {responsibilitiesList.slice(0, 4).map((r, i) => (
              <li key={i} style={{ marginBottom: 2 }}>
                {r}
              </li>
            ))}
          </ul>
        </div>
      )}

      {(agent.original_prompt_preview || telemetry?.output_preview || agent.input_fields.length > 0) && (
        <details style={{ marginTop: 10 }}>
          <summary className="mono" style={{ cursor: 'pointer', fontWeight: 700, fontSize: 11 }}>
            Prompt &amp; I/O Details
          </summary>
          <div className="mono" style={{ fontSize: 11, marginTop: 6, display: 'flex', flexDirection: 'column', gap: 6 }}>
            <div>
              <strong>Deps:</strong> {agent.dependencies.length > 0 ? agent.dependencies.join(', ') : 'None'} •{' '}
              <strong>In:</strong> {agent.input_fields.join(', ') || 'input'} •{' '}
              <strong>Out:</strong> {agent.output_fields.join(', ') || 'output'}
            </div>
            {agent.original_prompt_preview && (
              <pre
                className="pixel-panel-inset mono"
                style={{ margin: 0, padding: 8, fontSize: 10, maxHeight: 110, overflow: 'auto', whiteSpace: 'pre-wrap' }}
              >
                {agent.original_prompt_preview}
              </pre>
            )}
            {telemetry?.output_preview && (
              <pre
                className="pixel-panel-inset mono"
                style={{ margin: 0, padding: 8, fontSize: 10, maxHeight: 105, overflow: 'auto', whiteSpace: 'pre-wrap' }}
              >
                {telemetry.output_preview}
              </pre>
            )}
          </div>
        </details>
      )}
    </div>
  );
};
