import React, { useMemo } from 'react';
import { Radio, CheckCircle2, Clock, AlertCircle } from 'lucide-react';
import type { ActivityEvent, PipelineStep } from '../../types/enterprise';

const SIX_STAGES = [
  { step: 'ingest', label: '1. Ingest' },
  { step: 'graph', label: '2. Graph IR' },
  { step: 'index', label: '3. Index' },
  { step: 'analyst', label: '4. Analyst' },
  { step: 'optimize', label: '5. Optimize' },
  { step: 'diffs', label: '6. Diffs & Gate' },
];

interface LivePipelineStreamProps {
  events: ActivityEvent[];
  pipelineSteps?: PipelineStep[];
  wsConnected: boolean;
  busyLabel?: string | null;
}

function sourceBadgeStyle(src: string): { bg: string; fg: string; label: string } {
  if (src === 'mcp_agent') {
    return { bg: '#ede7f6', fg: '#4a2b7a', label: 'MCP' };
  }
  return { bg: '#e6e2d8', fg: '#4c463d', label: (src || 'MCP').toUpperCase() };
}

export const LivePipelineStream: React.FC<LivePipelineStreamProps> = ({
  events,
  pipelineSteps,
  wsConnected,
  busyLabel,
}) => {
  const stageMap = useMemo(() => {
    const out: Record<string, { status: string; duration_ms?: number; detail?: string }> = {};
    for (const s of pipelineSteps ?? []) {
      out[s.step] = { status: s.status, duration_ms: s.duration_ms, detail: s.detail };
    }
    if (!pipelineSteps || pipelineSteps.length === 0) {
      for (const ev of events) {
        if (SIX_STAGES.some((st) => st.step === ev.stage)) {
          out[ev.stage] = {
            status: ev.status,
            duration_ms: typeof ev.metrics?.duration_ms === 'number' ? ev.metrics.duration_ms : undefined,
            detail: ev.detail,
          };
        }
      }
    }
    return out;
  }, [pipelineSteps, events]);

  const recentEvents = useMemo(() => [...events].reverse().slice(0, 30), [events]);

  return (
    <section className="pixel-panel" style={{ padding: 14 }}>
      <div
        style={{
          display: 'flex',
          justifyContent: 'space-between',
          alignItems: 'center',
          flexWrap: 'wrap',
          gap: 10,
          marginBottom: 12,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <h2 className="pixel-title" style={{ fontSize: 12 }}>
            LIVE OPTIMIZATION PIPELINE &amp; TELEMETRY STREAM
          </h2>
          {busyLabel && (
            <span className="mono" style={{ fontSize: 11, color: '#8c4a0f', fontWeight: 700 }}>
              [{busyLabel}]
            </span>
          )}
        </div>

        <span
          className="mono"
          style={{
            display: 'inline-flex',
            alignItems: 'center',
            gap: 6,
            fontSize: 11,
            fontWeight: 700,
            padding: '3px 9px',
            borderRadius: 4,
            background: wsConnected ? 'var(--badge-pass-bg)' : 'var(--badge-warn-bg)',
            color: wsConnected ? 'var(--badge-pass-fg)' : 'var(--badge-warn-fg)',
            border: '1px solid currentColor',
          }}
        >
          <Radio size={12} />
          {wsConnected ? 'WS STREAM LIVE' : 'POLLING / OFFLINE'}
        </span>
      </div>

      {/* 6-Stage Visual Stepper */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
          gap: 8,
          marginBottom: 14,
        }}
      >
        {SIX_STAGES.map((st) => {
          const info = stageMap[st.step];
          const status = info?.status ?? 'idle';
          const bg =
            status === 'completed'
              ? 'var(--badge-pass-bg)'
              : status === 'started' || status === 'running'
                ? 'var(--badge-warn-bg)'
                : status === 'failed'
                  ? 'var(--badge-fail-bg)'
                  : 'var(--bg-inset)';
          return (
            <div
              key={st.step}
              className="mono"
              style={{
                background: bg,
                border: '2px solid var(--border-pixel)',
                padding: '7px 9px',
                borderRadius: 4,
                fontSize: 11,
              }}
            >
              <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', fontWeight: 700 }}>
                <span>{st.label}</span>
                {status === 'completed' ? (
                  <CheckCircle2 size={13} color="#1b5c3b" />
                ) : status === 'failed' ? (
                  <AlertCircle size={13} color="#8f221d" />
                ) : (
                  <Clock size={12} color="#665b4c" />
                )}
              </div>
              <div style={{ fontSize: 10, color: 'var(--ink-muted)', marginTop: 3 }}>
                {info?.duration_ms !== undefined ? `${info.duration_ms.toFixed(1)} ms` : status}
              </div>
            </div>
          );
        })}
      </div>

      {/* Activity Feed Rows */}
      <div
        className="mono"
        style={{
          maxHeight: 210,
          overflowY: 'auto',
          background: '#17231e',
          color: '#e6f4ea',
          borderRadius: 4,
          padding: 10,
          fontSize: 11,
          display: 'flex',
          flexDirection: 'column',
          gap: 6,
        }}
      >
        {recentEvents.length === 0 ? (
          <div style={{ color: '#9bb5a6' }}>
            Waiting for live MCP optimization activity from your connected coding agent...
          </div>
        ) : (
          recentEvents.map((ev) => {
            const badge = sourceBadgeStyle(ev.source);
            const tStr = new Date(ev.created_at * 1000).toLocaleTimeString();
            return (
              <div
                key={ev.event_id}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 8,
                  borderBottom: '1px solid #263b32',
                  paddingBottom: 4,
                  flexWrap: 'wrap',
                }}
              >
                <span style={{ color: '#8bb09a', fontSize: 10 }}>{tStr}</span>
                <span
                  style={{
                    background: badge.bg,
                    color: badge.fg,
                    padding: '1px 6px',
                    borderRadius: 3,
                    fontSize: 10,
                    fontWeight: 700,
                  }}
                >
                  {badge.label}
                </span>
                <strong style={{ color: '#f3d27a' }}>{ev.title}</strong>
                {ev.detail && <span style={{ color: '#cbe3d4' }}>— {ev.detail}</span>}
              </div>
            );
          })
        )}
      </div>
    </section>
  );
};
