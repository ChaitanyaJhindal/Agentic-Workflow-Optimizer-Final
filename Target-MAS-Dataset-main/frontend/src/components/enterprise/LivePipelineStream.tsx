import React, { useMemo } from 'react';
import { Radio, CheckCircle2, Clock, AlertCircle } from 'lucide-react';
import type { ActivityEvent, PipelineStep } from '../../types/enterprise';

const MCP_STAGES: { key: string; label: string; aliases: string[] }[] = [
  { key: 'inspect', label: '1. Inspect', aliases: ['ingest', 'graph', 'inspect', 'probe'] },
  { key: 'optimize', label: '2. Optimize', aliases: ['analyst', 'optimize', 'plan'] },
  { key: 'verify', label: '3. Verify', aliases: ['verify', 'gate', 'sandbox'] },
  { key: 'ready', label: '4. Ready', aliases: ['completed', 'session_updated'] },
];

interface LivePipelineStreamProps {
  events: ActivityEvent[];
  pipelineSteps?: PipelineStep[];
  wsConnected: boolean;
  busyLabel?: string | null;
}

export const LivePipelineStream: React.FC<LivePipelineStreamProps> = ({
  events,
  pipelineSteps,
  wsConnected,
  busyLabel,
}) => {
  const stageMap = useMemo(() => {
    const out: Record<string, { status: string; duration_ms?: number }> = {};
    const resolveKey = (raw: string): string | null => {
      const lower = raw.toLowerCase();
      for (const st of MCP_STAGES) {
        if (st.key === lower || st.aliases.includes(lower)) return st.key;
      }
      return null;
    };

    for (const s of pipelineSteps ?? []) {
      const k = resolveKey(s.step);
      if (k) out[k] = { status: s.status, duration_ms: s.duration_ms };
    }
    if (!pipelineSteps || pipelineSteps.length === 0) {
      for (const ev of events) {
        const k = resolveKey(ev.stage || '');
        if (k) {
          out[k] = {
            status: ev.status,
            duration_ms: typeof ev.metrics?.duration_ms === 'number' ? ev.metrics.duration_ms : undefined,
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
          marginBottom: 10,
        }}
      >
        <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
          <h2 className="pixel-title" style={{ fontSize: 12, margin: 0 }}>
            Live Status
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
          {wsConnected ? 'Connected' : 'Standby'}
        </span>
      </div>

      {/* 4-Stage MCP Stepper */}
      <div
        style={{
          display: 'grid',
          gridTemplateColumns: 'repeat(auto-fit, minmax(150px, 1fr))',
          gap: 8,
        }}
      >
        {MCP_STAGES.map((st) => {
          const info = stageMap[st.key];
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
              key={st.key}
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

      {/* Collapsible Activity Log */}
      <details open={recentEvents.length > 0 && recentEvents.some((e) => e.status === 'running' || e.status === 'started')} style={{ marginTop: 10 }}>
        <summary className="mono" style={{ cursor: 'pointer', fontSize: 11, color: 'var(--ink-muted)', fontWeight: 700 }}>
          Activity Log ({recentEvents.length})
        </summary>
        <div
          className="mono"
          style={{
            marginTop: 8,
            maxHeight: 190,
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
              Waiting for optimization activity from your connected coding agent...
            </div>
          ) : (
            recentEvents.map((ev) => {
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
                  <strong style={{ color: '#f3d27a' }}>{ev.title}</strong>
                  {ev.detail && <span style={{ color: '#cbe3d4' }}>— {ev.detail}</span>}
                </div>
              );
            })
          )}
        </div>
      </details>
    </section>
  );
};
