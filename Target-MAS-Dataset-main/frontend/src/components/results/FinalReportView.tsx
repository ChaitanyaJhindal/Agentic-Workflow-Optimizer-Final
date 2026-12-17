import React from 'react';
import { ArrowRight, Layers, TrendingDown } from 'lucide-react';
import { FinalOptimizationReport } from '../../types/workplace';

interface Props {
  report: FinalOptimizationReport;
}

export const FinalReportView: React.FC<Props> = ({ report }) => {
  const rows = report.before_after ?? [];
  const engines = report.engines ?? [];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Standard Before vs. After Table */}
      <div className="pixel-panel-inset" style={{ padding: 12 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8, flexWrap: 'wrap', gap: 6 }}>
          <strong className="mono" style={{ fontSize: 12, display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <TrendingDown size={14} color="var(--accent-forest)" /> Before vs. After Comparison
          </strong>
          <span className="pixel-badge pixel-badge-pass" style={{ textTransform: 'none' }}>{report.data_basis_label}</span>
        </div>

        <div style={{ overflowX: 'auto' }}>
          <table className="mono" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 12 }}>
            <thead>
              <tr style={{ background: 'var(--bg-paper)' }}>
                <th style={{ textAlign: 'left', padding: '7px 10px', borderBottom: '2px solid var(--border-pixel)' }}>Metric</th>
                <th style={{ textAlign: 'right', padding: '7px 10px', borderBottom: '2px solid var(--border-pixel)' }}>Before</th>
                <th style={{ textAlign: 'right', padding: '7px 10px', borderBottom: '2px solid var(--border-pixel)' }}>After</th>
                <th style={{ textAlign: 'right', padding: '7px 10px', borderBottom: '2px solid var(--border-pixel)' }}>Improvement</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.metric} style={{ borderBottom: '1px solid var(--border-pixel)' }}>
                  <td style={{ padding: '7px 10px', fontWeight: 600 }}>{r.metric}</td>
                  <td style={{ padding: '7px 10px', textAlign: 'right', color: 'var(--ink-muted)' }}>{r.before_display}</td>
                  <td style={{ padding: '7px 10px', textAlign: 'right', fontWeight: 700 }}>{r.after_display}</td>
                  <td style={{ padding: '7px 10px', textAlign: 'right' }}>
                    <span className={`pixel-badge ${r.improvement_pct > 0 ? 'pixel-badge-pass' : 'pixel-badge-unavail'}`}>
                      {r.improvement_pct > 0 ? `-${r.improvement_pct.toFixed(1)}% (${r.delta_display})` : r.delta_display}
                    </span>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Engine-by-Engine Impact Attribution */}
      {engines.length > 0 && (
        <div style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
          <div className="mono" style={{ fontSize: 12, fontWeight: 700, display: 'inline-flex', alignItems: 'center', gap: 6 }}>
            <Layers size={14} color="var(--accent-slate)" /> Optimization Breakdown by Engine ({engines.length})
          </div>

          {engines.map((eng) => (
            <div key={eng.engine_id} className="pixel-panel-inset" style={{ padding: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
              <div style={{ display: 'flex', alignItems: 'center', gap: 8, flexWrap: 'wrap' }}>
                <strong style={{ fontSize: 14 }}>{eng.engine_name}</strong>
                <span className="pixel-badge pixel-badge-pass">${eng.monthly_savings_usd.toFixed(2)}/mo</span>
                {eng.cost_reduction_pct > 0 && <span className="pixel-badge">-{eng.cost_reduction_pct.toFixed(1)}% Cost</span>}
                {eng.token_reduction_pct > 0 && <span className="pixel-badge">-{eng.token_reduction_pct.toFixed(1)}% Tokens</span>}
                {eng.latency_reduction_pct > 0 && <span className="pixel-badge">-{eng.latency_reduction_pct.toFixed(1)}% Latency</span>}
                <span className="mono" style={{ marginLeft: 'auto', fontSize: 11, color: 'var(--ink-muted)' }}>
                  Targets: {eng.target_agents.join(', ')}
                </span>
              </div>

              <div style={{ fontSize: 12, color: 'var(--ink-muted)' }}>{eng.summary_tagline}</div>

              {eng.share_of_savings_pct > 0 && (
                <div>
                  <div className="mono" style={{ display: 'flex', justifyContent: 'space-between', fontSize: 10, marginBottom: 3 }}>
                    <span>Share of Monthly Savings</span>
                    <strong>{eng.share_of_savings_pct.toFixed(1)}%</strong>
                  </div>
                  <div style={{ height: 7, background: 'var(--bg-paper)', border: '1px solid var(--border-pixel)' }}>
                    <div style={{ height: '100%', width: `${Math.max(4, Math.min(100, eng.share_of_savings_pct))}%`, background: 'var(--accent-forest)' }} />
                  </div>
                </div>
              )}

              <div style={{ display: 'grid', gridTemplateColumns: '1fr auto 1fr', gap: 8, alignItems: 'center', background: 'var(--bg-paper)', border: '1px solid var(--border-pixel)', padding: 8, fontSize: 12 }}>
                <div>
                  <div className="mono" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>BEFORE</div>
                  <div>{eng.before_summary}</div>
                </div>
                <ArrowRight size={15} color="var(--accent-forest)" />
                <div>
                  <div className="mono" style={{ fontSize: 10, color: 'var(--accent-forest)', fontWeight: 700 }}>AFTER</div>
                  <div style={{ fontWeight: 600 }}>{eng.after_summary}</div>
                </div>
              </div>

              {eng.changes.length > 0 && (
                <details style={{ fontSize: 11 }}>
                  <summary className="mono" style={{ cursor: 'pointer', fontWeight: 600, color: 'var(--accent-slate)' }}>
                    View {eng.changes.length} applied change(s)
                  </summary>
                  <div style={{ display: 'flex', flexDirection: 'column', gap: 4, marginTop: 6 }}>
                    {eng.changes.map((ch, idx) => (
                      <div key={idx} className="mono" style={{ padding: '4px 8px', background: 'var(--bg-paper)', border: '1px solid var(--border-pixel)' }}>
                        <strong>{ch.title}</strong> ({ch.target_agents.join(', ')}) — {ch.impact_label}
                      </div>
                    ))}
                  </div>
                </details>
              )}
            </div>
          ))}
        </div>
      )}
    </div>
  );
};
