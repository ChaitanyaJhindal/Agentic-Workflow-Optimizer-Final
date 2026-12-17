import React from 'react';
import { CheckCircle2, ArrowRight, Bot, Cpu } from 'lucide-react';
import {
  TraceTurn,
  badgeClassForStatus,
  formatMs,
  formatTime,
  friendlyStepLabel,
  summarizeHarnessPayload,
} from './adminTraceTypes';

interface Props {
  harnessName: string;
  turns: TraceTurn[];
}

export const TraceConversationView: React.FC<Props> = ({ harnessName, turns }) => {
  if (!turns.length) {
    return (
      <div className="pixel-panel-inset" style={{ padding: 16, fontSize: 13, color: 'var(--ink-muted)' }}>
        No MCP conversation turns recorded for this session yet.
      </div>
    );
  }

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 12 }}>
      {turns.map((t) => {
        const pills = summarizeHarnessPayload(t.harness_response);
        const instrText =
          typeof t.awo_instruction === 'string'
            ? t.awo_instruction
            : JSON.stringify(t.awo_instruction, null, 2);

        return (
          <div key={t.event_id} className="pixel-panel-inset" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 10 }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
              <span className="pixel-badge pixel-badge-unavail">Turn {t.turn_number}</span>
              <strong style={{ fontSize: 14 }}>{friendlyStepLabel(t.trace_key, t.phase_in)}</strong>
              <span className={badgeClassForStatus(t.status)}>{t.status}</span>
              <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
                {t.phase_in || 'START'} <ArrowRight size={11} style={{ verticalAlign: 'middle' }} /> {t.phase_out || t.status}
              </span>
              <span className="mono" style={{ marginLeft: 'auto', fontSize: 11, color: 'var(--ink-muted)' }}>
                {formatMs(t.latency_ms)} · {formatTime(t.created_at)}
              </span>
            </div>

            {t.instruction_completed && (
              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 6,
                  padding: '5px 8px',
                  background: 'var(--badge-pass-bg)',
                  color: 'var(--badge-pass-fg)',
                  border: '1px solid var(--border-pixel)',
                  fontSize: 12,
                }}
              >
                <CheckCircle2 size={14} />
                <span><strong>Completed:</strong> {t.instruction_completed}</span>
              </div>
            )}

            <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 10 }}>
              <div style={{ background: 'var(--bg-paper)', border: '2px solid var(--border-pixel)', padding: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 700, marginBottom: 6, color: 'var(--accent-slate)' }}>
                  <Bot size={14} /> Harness Sent ({harnessName || 'unknown'})
                </div>
                <div style={{ display: 'flex', flexWrap: 'wrap', gap: 6, marginBottom: 8 }}>
                  {pills.length ? (
                    pills.map((pill, i) => (
                      <span key={i} className="pixel-badge" style={{ background: '#fffdf6', textTransform: 'none', fontSize: 11 }}>
                        {pill}
                      </span>
                    ))
                  ) : (
                    <span style={{ fontSize: 12, color: 'var(--ink-muted)' }}>Empty observation</span>
                  )}
                </div>
                <details style={{ fontSize: 11 }}>
                  <summary style={{ cursor: 'pointer', color: 'var(--ink-muted)', fontWeight: 600 }}>Inspect raw JSON</summary>
                  <pre className="mono" style={{ margin: '6px 0 0', fontSize: 11, whiteSpace: 'pre-wrap', maxHeight: 220, overflow: 'auto' }}>
                    {JSON.stringify(t.harness_response, null, 2)}
                  </pre>
                </details>
              </div>

              <div style={{ background: '#fffdf6', border: '2px solid var(--border-pixel)', padding: 10 }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 6, fontSize: 12, fontWeight: 700, marginBottom: 6, color: 'var(--accent-forest)' }}>
                  <Cpu size={14} /> AWO Instructed
                </div>
                <div style={{ fontSize: 13, lineHeight: 1.45, whiteSpace: 'pre-wrap' }}>
                  {instrText || 'No instruction emitted.'}
                </div>
                {t.error && (
                  <div style={{ marginTop: 8, padding: 6, background: 'var(--badge-fail-bg)', color: 'var(--badge-fail-fg)', fontSize: 11 }}>
                    Error: {t.error}
                  </div>
                )}
              </div>
            </div>
          </div>
        );
      })}
    </div>
  );
};
