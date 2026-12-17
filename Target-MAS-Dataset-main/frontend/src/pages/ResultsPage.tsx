import React, { useState } from 'react';
import { ArrowRight, CheckCircle2, AlertCircle, Clock, Copy, Download, PlugZap, Printer } from 'lucide-react';
import { FinalReportView } from '../components/results/FinalReportView';
import { useWorkplaceStore } from '../store/workplaceStore';

function renderInline(text: string): React.ReactNode[] {
  return text.split(/(`[^`]+`|\*\*[^*]+\*\*)/g).map((p, idx) => {
    if (p.startsWith('`') && p.endsWith('`') && p.length >= 2) {
      return <code key={idx} className="mono" style={{ background: 'var(--bg-inset)', padding: '1px 4px', borderRadius: 3 }}>{p.slice(1, -1)}</code>;
    }
    if (p.startsWith('**') && p.endsWith('**') && p.length >= 4) return <strong key={idx}>{p.slice(2, -2)}</strong>;
    return <React.Fragment key={idx}>{p}</React.Fragment>;
  });
}

const StructuredMarkdown: React.FC<{ markdown: string }> = ({ markdown }) => {
  const lines = markdown.replace(/\r\n/g, '\n').split('\n');
  const blocks: React.ReactNode[] = [];
  for (let i = 0; i < lines.length; ) {
    const trimmed = lines[i].trim();
    if (!trimmed) { i += 1; continue; }
    if (trimmed.startsWith('### ')) { blocks.push(<h4 key={i} style={{ margin: '10px 0 4px', fontSize: 13 }}>{renderInline(trimmed.slice(4))}</h4>); i += 1; }
    else if (trimmed.startsWith('## ')) { blocks.push(<h3 key={i} style={{ margin: '12px 0 6px', fontSize: 14, borderBottom: '1px solid var(--border-pixel)', paddingBottom: 3 }}>{renderInline(trimmed.slice(3))}</h3>); i += 1; }
    else if (trimmed.startsWith('# ')) { blocks.push(<h2 key={i} style={{ margin: '4px 0 8px', fontSize: 16 }}>{renderInline(trimmed.slice(2))}</h2>); i += 1; }
    else if (trimmed.startsWith('|')) {
      const tbl: string[] = [];
      while (i < lines.length && lines[i].trim().startsWith('|')) { tbl.push(lines[i].trim()); i += 1; }
      const rows = tbl.filter((r) => !/^\|[\s:-]+\|/.test(r)).map((r) => r.slice(1, -1).split('|').map((c) => c.trim()));
      if (rows.length > 0) {
        const [head, ...body] = rows;
        blocks.push(
          <div key={`t_${i}`} style={{ overflowX: 'auto', margin: '8px 0' }}>
            <table className="mono" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
              <thead><tr style={{ background: 'var(--bg-inset)' }}>{head.map((h, hi) => <th key={hi} style={{ textAlign: 'left', padding: '5px 8px', borderBottom: '2px solid var(--border-pixel)' }}>{renderInline(h)}</th>)}</tr></thead>
              <tbody>{body.map((r, ri) => <tr key={ri}>{r.map((c, ci) => <td key={ci} style={{ padding: '5px 8px', borderBottom: '1px solid var(--border-pixel)' }}>{renderInline(c)}</td>)}</tr>)}</tbody>
            </table>
          </div>
        );
      }
    } else if (trimmed.startsWith('- ') || trimmed.startsWith('* ')) {
      const items: string[] = [];
      while (i < lines.length && (lines[i].trim().startsWith('- ') || lines[i].trim().startsWith('* '))) { items.push(lines[i].trim().slice(2)); i += 1; }
      blocks.push(<ul key={`u_${i}`} style={{ margin: '6px 0', paddingLeft: 18, fontSize: 12 }}>{items.map((it, ii) => <li key={ii} style={{ marginBottom: 3 }}>{renderInline(it)}</li>)}</ul>);
    } else { blocks.push(<p key={i} style={{ margin: '5px 0', fontSize: 12 }}>{renderInline(trimmed)}</p>); i += 1; }
  }
  return <div>{blocks}</div>;
};

function downloadFile(filename: string, content: string, mime: string) {
  const url = URL.createObjectURL(new Blob([content], { type: mime }));
  const a = document.createElement('a');
  a.href = url; a.download = filename; a.click();
  URL.revokeObjectURL(url);
}

export const ResultsPage: React.FC = () => {
  const { overview, baseline, activeSessionBundle, activeReportBundle, setActiveTab } = useWorkplaceStore();
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  if (!overview) {
    return (
      <section className="pixel-panel" style={{ padding: 20 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 12 }}>
          <div>
            <div className="pixel-title" style={{ fontSize: 13 }}>No Results Yet</div>
            <div className="mono" style={{ fontSize: 12, color: 'var(--ink-muted)', marginTop: 6 }}>
              Run AWO from your coding agent to view verification status, savings, and code diffs here.
            </div>
          </div>
          <button type="button" className="pixel-btn pixel-btn-primary" style={{ padding: '8px 14px', fontSize: 12 }} onClick={() => setActiveTab('enterprise')}>
            <PlugZap size={14} /> Connect Coding Agent <ArrowRight size={14} />
          </button>
        </div>
      </section>
    );
  }

  const copyText = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    setTimeout(() => setCopiedKey(null), 1500);
  };

  const summary = activeSessionBundle?.summary;
  const ver = activeSessionBundle?.verification || {};
  const hasVer = 'passed' in ver;
  const verPassed = Boolean(ver.passed);
  const decisionFlips = Number(ver.tier1_decision_flips ?? summary?.decision_flips ?? 0);
  const sampleCount = Number(ver.sample_count ?? summary?.verification_sample_count ?? 0);
  const failures: string[] = Array.isArray(ver.failures) ? ver.failures.map(String) : [];
  const realSamples: Record<string, any>[] = Array.isArray(ver.samples)
    ? ver.samples
    : Array.isArray(ver.sample_comparisons)
    ? ver.sample_comparisons
    : [];

  const isMeasured = summary?.telemetry_mode === 'measured';
  const traceCount = summary?.historical_trace_count ?? baseline?.matched_input_count ?? 0;
  const finalReport = activeReportBundle?.final_report ?? null;
  const estSavings = Number(finalReport?.headline?.monthly_savings_usd ?? summary?.estimated_monthly_savings_usd ?? 0);
  const candidates = activeSessionBundle?.review?.candidates ?? Object.values(overview.discovered_candidates_by_dimension || {}).flat();
  const totalPer1k = Number(
    finalReport?.headline?.savings_per_1k_runs_usd ??
      candidates.reduce((acc, c: any) => acc + Math.max(0, Number(c.estimated_savings_usd_per_1k_runs || 0)), 0)
  );
  const tokRedPct = Number(finalReport?.headline?.token_reduction_pct ?? summary?.estimated_token_reduction_pct ?? 0);
  const latRedPct = Number(finalReport?.headline?.latency_reduction_pct ?? summary?.estimated_latency_reduction_pct ?? 0);
  const baseTokens = Number(baseline?.metrics?.workflow_mean_tokens ?? 0);
  const baseLat = Number(baseline?.metrics?.workflow_mean_latency_seconds ?? 0);
  const diffs = activeSessionBundle?.diffs ?? [];
  const markdownText = finalReport?.markdown || activeReportBundle?.markdown_report || activeSessionBundle?.pr_markdown || '';
  const jsonText = JSON.stringify(finalReport ?? activeReportBundle?.json_report ?? {}, null, 2);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {/* Section 1: Verification Verdict */}
      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 10 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 10 }}>
            {hasVer ? (verPassed ? <CheckCircle2 size={18} color="#1b5c3b" /> : <AlertCircle size={18} color="#8f221d" />) : <Clock size={18} color="#665b4c" />}
            <span className={`pixel-badge ${hasVer ? (verPassed ? 'pixel-badge-pass' : 'pixel-badge-fail') : 'pixel-badge-unavail'}`} style={{ fontSize: 12, padding: '4px 10px' }}>
              {hasVer ? (verPassed ? 'Verified — Passed' : 'Verification Failed') : 'Verification Pending'}
            </span>
          </div>
          <div className="mono" style={{ fontSize: 12, display: 'flex', gap: 16, flexWrap: 'wrap' }}>
            {hasVer ? (
              <>
                <span><strong>Decision Flips:</strong> {decisionFlips}</span>
                <span><strong>Samples Checked:</strong> {sampleCount}</span>
              </>
            ) : (
              <span style={{ color: 'var(--ink-muted)' }}>Run sandbox verification in your IDE to certify behavioral equivalence.</span>
            )}
          </div>
        </div>

        {hasVer && !verPassed && failures.length > 0 && (
          <ul className="mono" style={{ margin: '10px 0 0', paddingLeft: 18, fontSize: 11, color: 'var(--badge-fail-fg)' }}>
            {failures.map((f, idx) => <li key={idx}>{f}</li>)}
          </ul>
        )}

        {realSamples.length > 0 && (
          <div style={{ marginTop: 12, display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 10 }}>
            {realSamples.slice(0, 6).map((s, idx) => (
              <div key={idx} className="pixel-panel-inset mono" style={{ padding: 10, fontSize: 11 }}>
                <div style={{ fontWeight: 700, marginBottom: 4 }}>{s.node_id || s.agent_id || `Sample #${idx + 1}`}</div>
                <div style={{ color: 'var(--ink-muted)' }}><strong>Before:</strong> {typeof s.baseline_output === 'string' ? s.baseline_output : JSON.stringify(s.baseline_output ?? s.reference ?? '')}</div>
                <div style={{ marginTop: 4 }}><strong>After:</strong> {typeof s.optimized_output === 'string' ? s.optimized_output : JSON.stringify(s.optimized_output ?? s.response ?? '')}</div>
              </div>
            ))}
          </div>
        )}
      </section>

      {/* Section 2: Savings & Impact Summary */}
      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 10 }}>
          <h2 className="pixel-title" style={{ fontSize: 12, margin: 0 }}>Savings &amp; Impact</h2>
          <span className={`pixel-badge ${isMeasured ? 'pixel-badge-pass' : 'pixel-badge-unavail'}`}>
            {isMeasured ? `Measured (${traceCount} traces)` : 'Static Estimate'}
          </span>
        </div>

        <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 10, marginBottom: 12 }}>
          <div className="pixel-panel-inset mono" style={{ padding: 10 }}>
            <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Monthly Savings</div>
            <div style={{ fontSize: 18, fontWeight: 700, color: 'var(--accent-forest)', marginTop: 2 }}>${estSavings.toFixed(2)}/mo</div>
            <div style={{ fontSize: 11, marginTop: 2 }}>${totalPer1k.toFixed(2)} saved / 1k runs</div>
          </div>
          <div className="pixel-panel-inset mono" style={{ padding: 10 }}>
            <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Token Reduction</div>
            <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>-{tokRedPct.toFixed(1)}%</div>
            {isMeasured && baseTokens > 0 && <div style={{ fontSize: 11, marginTop: 2 }}>Baseline: {Math.round(baseTokens)} tok/run</div>}
          </div>
          <div className="pixel-panel-inset mono" style={{ padding: 10 }}>
            <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Latency Reduction</div>
            <div style={{ fontSize: 18, fontWeight: 700, marginTop: 2 }}>-{latRedPct.toFixed(1)}%</div>
            {isMeasured && baseLat > 0 && <div style={{ fontSize: 11, marginTop: 2 }}>Baseline: {baseLat.toFixed(2)}s/run</div>}
          </div>
        </div>

        {finalReport ? (
          <FinalReportView report={finalReport} />
        ) : (
          candidates.length > 0 && (
            <div style={{ overflowX: 'auto' }}>
              <table className="mono" style={{ width: '100%', borderCollapse: 'collapse', fontSize: 11 }}>
                <thead>
                  <tr style={{ background: 'var(--bg-inset)' }}>
                    <th style={{ textAlign: 'left', padding: '6px 8px' }}>Engine</th>
                    <th style={{ textAlign: 'left', padding: '6px 8px' }}>Target Agent(s)</th>
                    <th style={{ textAlign: 'left', padding: '6px 8px' }}>Change</th>
                    <th style={{ textAlign: 'right', padding: '6px 8px' }}>Est. Impact</th>
                    <th style={{ textAlign: 'left', padding: '6px 8px' }}>Risk</th>
                  </tr>
                </thead>
                <tbody>
                  {candidates.map((c: any, idx: number) => {
                    const pct = Math.round(Number(c.estimated_cost_reduction_pct ?? c.estimated_reduction_pct ?? 0));
                    return (
                      <tr key={c.candidate_id || idx} style={{ borderTop: '1px solid var(--border-pixel)' }}>
                        <td style={{ padding: '6px 8px' }}>{c.dimension_label || c.dimension}</td>
                        <td style={{ padding: '6px 8px' }}>{(c.target_agents || []).join(', ') || 'workflow'}</td>
                        <td style={{ padding: '6px 8px' }}>{c.title}</td>
                        <td style={{ padding: '6px 8px', textAlign: 'right', fontWeight: 700, color: 'var(--accent-forest)' }}>{pct > 0 ? `-${pct}%` : 'Quality / Latency'}</td>
                        <td style={{ padding: '6px 8px' }}>{c.risk_level || 'low'}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          )
        )}
      </section>

      {/* Section 3: Code Patches & Audit Report */}
      {diffs.length > 0 && (
        <section className="pixel-panel" style={{ padding: 14 }}>
          <h2 className="pixel-title" style={{ fontSize: 12, margin: '0 0 10px' }}>Code Patches ({diffs.length})</h2>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 8 }}>
            {diffs.map((d, idx) => (
              <details key={d.file_path || idx} open={idx === 0} className="pixel-panel-inset" style={{ padding: 10 }}>
                <summary className="mono" style={{ cursor: 'pointer', fontWeight: 700, fontSize: 11, display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
                  <span>{d.file_path}</span>
                  <button type="button" className="pixel-btn" style={{ padding: '2px 8px', fontSize: 10 }} onClick={(e) => { e.preventDefault(); copyText(`diff_${idx}`, d.unified_diff); }}>
                    <Copy size={11} /> {copiedKey === `diff_${idx}` ? 'Copied!' : 'Copy Diff'}
                  </button>
                </summary>
                <pre className="mono" style={{ margin: '8px 0 0', padding: 8, background: '#17231e', color: '#d8f3dc', borderRadius: 4, fontSize: 10, overflowX: 'auto', whiteSpace: 'pre-wrap' }}>
                  {d.unified_diff}
                </pre>
              </details>
            ))}
          </div>
        </section>
      )}

      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
          <h2 className="pixel-title" style={{ fontSize: 12, margin: 0 }}>Final Optimization Report</h2>
          <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
            <button type="button" className="pixel-btn" style={{ padding: '4px 10px', fontSize: 11 }} onClick={() => window.print()}>
              <Printer size={12} /> Print / PDF
            </button>
            {markdownText && (
              <>
                <button type="button" className="pixel-btn" style={{ padding: '4px 10px', fontSize: 11 }} onClick={() => copyText('md', markdownText)}>
                  <Copy size={12} /> {copiedKey === 'md' ? 'Copied!' : 'Copy Markdown'}
                </button>
                <button type="button" className="pixel-btn" style={{ padding: '4px 10px', fontSize: 11 }} onClick={() => downloadFile(`${overview.workflow_name}_audit.md`, markdownText, 'text/markdown')}>
                  <Download size={12} /> Download .md
                </button>
              </>
            )}
            <button type="button" className="pixel-btn" style={{ padding: '4px 10px', fontSize: 11 }} onClick={() => downloadFile(`${overview.workflow_name}_audit.json`, jsonText, 'application/json')}>
              <Download size={12} /> Download .json
            </button>
          </div>
        </div>
        {markdownText ? <StructuredMarkdown markdown={markdownText} /> : <div className="mono" style={{ fontSize: 12, color: 'var(--ink-muted)' }}>No markdown report attached to this session yet.</div>}
        <details style={{ marginTop: 12 }}>
          <summary className="mono" style={{ cursor: 'pointer', fontSize: 11, color: 'var(--ink-muted)', fontWeight: 700 }}>Developer JSON</summary>
          <pre className="pixel-panel-inset mono" style={{ marginTop: 8, padding: 10, fontSize: 10, maxHeight: 280, overflow: 'auto', whiteSpace: 'pre-wrap' }}>{jsonText}</pre>
        </details>
      </section>
    </div>
  );
};
