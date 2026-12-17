import React, { useState } from 'react';
import { RotateCcw, TrendingUp, ChevronDown, ChevronRight } from 'lucide-react';
import {
  TraceEvent,
  TraceIteration,
  badgeClassForStatus,
  formatMs,
  formatUsd,
} from './adminTraceTypes';

export const ImprovementsAndRetriesView: React.FC<{ iterations: TraceIteration[] }> = ({ iterations }) => {
  if (!iterations.length) {
    return (
      <div className="pixel-panel-inset" style={{ padding: 16, fontSize: 13, color: 'var(--ink-muted)' }}>
        No gate checks, re-iterations, or wave improvements recorded yet.
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
      {iterations.map((it) => {
        const isDelta = it.trace_key === 'improvement.wave_delta';
        const costDelta = it.metrics?.cost_delta_pct as number | undefined;
        const latDelta = it.metrics?.latency_delta_pct as number | undefined;
        const tokSaved = it.metrics?.tokens_saved as number | undefined;
        const reason = it.metrics?.reason_code as string | undefined;
        const failures = Array.isArray(it.output?.failures) ? (it.output.failures as string[]) : [];

        return (
          <div
            key={it.event_id}
            className="pixel-panel-inset"
            style={{
              padding: 12,
              background: isDelta ? 'var(--badge-pass-bg)' : 'var(--bg-inset)',
            }}
          >
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              {isDelta ? <TrendingUp size={15} color="var(--accent-forest)" /> : <RotateCcw size={15} />}
              <strong style={{ fontSize: 13 }}>{it.title}</strong>
              <span className={badgeClassForStatus(it.status)}>{it.status}</span>
              <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>{it.trace_key}</span>
              <span className="mono" style={{ marginLeft: 'auto', fontSize: 11 }}>{formatMs(it.latency_ms)}</span>
            </div>

            <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', marginTop: 8, fontSize: 12 }}>
              {typeof tokSaved === 'number' && <span className="pixel-badge">Tokens Saved: {tokSaved}</span>}
              {typeof costDelta === 'number' && <span className="pixel-badge">Cost Delta: {costDelta > 0 ? `+${costDelta.toFixed(1)}` : costDelta.toFixed(1)}%</span>}
              {typeof latDelta === 'number' && <span className="pixel-badge">Latency Delta: {latDelta > 0 ? `+${latDelta.toFixed(1)}` : latDelta.toFixed(1)}%</span>}
              {reason && <span className="pixel-badge pixel-badge-warn">Reason: {reason}</span>}
            </div>

            {failures.length > 0 && (
              <div style={{ marginTop: 8, fontSize: 12, color: 'var(--badge-fail-fg)' }}>
                {failures.join(' · ')}
              </div>
            )}
          </div>
        );
      })}
    </div>
  );
};

const CATEGORIES: Array<{ label: string; prefix: string }> = [
  { label: 'All', prefix: '' },
  { label: 'MCP', prefix: 'mcp.' },
  { label: 'LLM / JEV', prefix: 'llm.' },
  { label: 'Compiler', prefix: 'compiler.' },
  { label: 'Gate', prefix: 'gate.' },
  { label: 'Improvement', prefix: 'improvement.' },
  { label: 'Proxy', prefix: 'proxy.' },
];

export const CostAndEventsView: React.FC<{
  costByModel: Record<string, number>;
  latencyByKey: Record<string, number>;
  events: TraceEvent[];
}> = ({ costByModel, latencyByKey, events }) => {
  const [prefix, setPrefix] = useState<string>('');
  const [expandedId, setExpandedId] = useState<string>('');

  const modelRows = Object.entries(costByModel).sort((a, b) => b[1] - a[1]);
  const maxCost = Math.max(0.000001, ...modelRows.map(([, v]) => v));
  const latRows = Object.entries(latencyByKey).sort((a, b) => b[1] - a[1]).slice(0, 8);
  const maxLat = Math.max(1, ...latRows.map(([, v]) => v));

  const filtered = events.filter((e) => !prefix || e.trace_key.startsWith(prefix));

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 12 }}>
        <div className="pixel-panel-inset" style={{ padding: 10 }}>
          <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 8 }}>Cost Breakdown by Model</div>
          {!modelRows.length ? (
            <div style={{ fontSize: 12, color: 'var(--ink-muted)' }}>No internal LLM/JEV spend in this session ($0.00).</div>
          ) : (
            modelRows.map(([model, cost]) => (
              <div key={model} style={{ marginBottom: 6 }}>
                <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
                  <span>{model}</span>
                  <strong>{formatUsd(cost)}</strong>
                </div>
                <div style={{ height: 7, background: 'var(--bg-paper)', border: '1px solid var(--border-pixel)' }}>
                  <div style={{ height: '100%', width: `${Math.max(4, (cost / maxCost) * 100)}%`, background: 'var(--accent-forest)' }} />
                </div>
              </div>
            ))
          )}
        </div>

        <div className="pixel-panel-inset" style={{ padding: 10 }}>
          <div style={{ fontSize: 12, fontWeight: 700, marginBottom: 8 }}>Latency Breakdown by Step Key</div>
          {!latRows.length ? (
            <div style={{ fontSize: 12, color: 'var(--ink-muted)' }}>No step timings recorded.</div>
          ) : (
            latRows.map(([k, ms]) => (
              <div key={k} style={{ marginBottom: 6 }}>
                <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 11 }}>
                  <span>{k}</span>
                  <strong>{formatMs(ms)}</strong>
                </div>
                <div style={{ height: 7, background: 'var(--bg-paper)', border: '1px solid var(--border-pixel)' }}>
                  <div style={{ height: '100%', width: `${Math.max(4, (ms / maxLat) * 100)}%`, background: 'var(--accent-slate)' }} />
                </div>
              </div>
            ))
          )}
        </div>
      </div>

      <div>
        <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginBottom: 8, alignItems: 'center' }}>
          <strong style={{ fontSize: 12, marginRight: 4 }}>Filter Events ({filtered.length}):</strong>
          {CATEGORIES.map((c) => (
            <button
              key={c.label}
              type="button"
              onClick={() => setPrefix(c.prefix)}
              className={`pixel-btn mono ${prefix === c.prefix ? 'pixel-btn-primary' : ''}`}
              style={{ padding: '4px 9px', fontSize: 11 }}
            >
              {c.label}
            </button>
          ))}
        </div>

        <div style={{ display: 'flex', flexDirection: 'column', gap: 6 }}>
          {filtered.map((ev) => {
            const isOpen = expandedId === ev.event_id;
            return (
              <div key={ev.event_id} className="pixel-panel-inset" style={{ padding: '7px 10px' }}>
                <div
                  onClick={() => setExpandedId(isOpen ? '' : ev.event_id)}
                  style={{ display: 'flex', alignItems: 'center', gap: 8, cursor: 'pointer', flexWrap: 'wrap' }}
                >
                  {isOpen ? <ChevronDown size={13} /> : <ChevronRight size={13} />}
                  <strong className="mono" style={{ fontSize: 11 }}>{ev.trace_key}</strong>
                  <span style={{ fontSize: 12 }}>{ev.title}</span>
                  {ev.model_id && <span className="pixel-badge" style={{ fontSize: 10 }}>{ev.model_id}</span>}
                  <span style={{ marginLeft: 'auto', display: 'inline-flex', alignItems: 'center', gap: 8 }} className="mono">
                    <span className={badgeClassForStatus(ev.status)} style={{ fontSize: 10 }}>{ev.status}</span>
                    <span style={{ fontSize: 11 }}>{formatUsd(ev.cost_usd)}</span>
                    <span style={{ fontSize: 11 }}>{formatMs(ev.latency_ms)}</span>
                  </span>
                </div>
                {isOpen && (
                  <pre className="mono" style={{ margin: '8px 0 0', padding: 8, background: 'var(--bg-paper)', fontSize: 11, whiteSpace: 'pre-wrap', maxHeight: 220, overflow: 'auto' }}>
                    {JSON.stringify(
                      {
                        caller: ev.caller,
                        tokens: { prompt: ev.prompt_tokens, completion: ev.completion_tokens },
                        input: ev.input,
                        output: ev.output,
                        metrics: ev.metrics,
                        error: ev.error || undefined,
                      },
                      null,
                      2
                    )}
                  </pre>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
