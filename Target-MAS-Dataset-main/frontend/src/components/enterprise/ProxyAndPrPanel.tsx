import React, { useMemo, useState } from 'react';
import { Globe, Zap, Copy, GitPullRequest } from 'lucide-react';
import { isStaticDemoMode } from '../../services/staticMode';
import { enterpriseFetch, getApiBaseUrl } from '../../services/apiConfig';
import type { PrLintResult, ProxyPlayRun } from '../../types/enterprise';

function buildSnippets(proxyBase: string): Record<'python' | 'typescript' | 'curl', string> {
  return {
    python: `from openai import OpenAI

# 1-Line Integration: route existing SDK traffic through AWO Semantic Cache + Routing
client = OpenAI(base_url="${proxyBase}", api_key="awo-managed")
resp = client.chat.completions.create(
    model="openai/gpt-oss-120b",
    messages=[{"role": "user", "content": "Extract JSON vendor & total"}],
)`,
    typescript: `import OpenAI from "openai";

const client = new OpenAI({
  baseURL: "${proxyBase}",
  apiKey: "awo-managed",
});
const resp = await client.chat.completions.create({
  model: "openai/gpt-oss-120b",
  messages: [{ role: "user", content: "Extract JSON vendor & total" }],
});`,
    curl: `curl -X POST ${proxyBase}/chat/completions \\
  -H "Content-Type: application/json" \\
  -H "X-AWO-Tenant: acme-prod" \\
  -H "X-AWO-Policy: balanced" \\
  -d '{"model":"openai/gpt-oss-120b","messages":[{"role":"user","content":"Extract JSON total"}]}'`,
  };
}

interface ProxyAndPrPanelProps {
  onBusyChange?: (label: string | null) => void;
  onLedgerUpdated?: () => void;
  onViewOffice?: () => void;
}

export const ProxyAndPrPanel: React.FC<ProxyAndPrPanelProps> = ({
  onBusyChange,
  onLedgerUpdated,
  onViewOffice,
}) => {
  const [langTab, setLangTab] = useState<'python' | 'typescript' | 'curl'>('python');
  const [copied, setCopied] = useState<boolean>(false);
  const [model, setModel] = useState<string>('openai/gpt-oss-120b');
  const [policy, setPolicy] = useState<'balanced' | 'aggressive' | 'passthrough'>('balanced');
  const [tenantId, setTenantId] = useState<string>('default');
  const [simulate, setSimulate] = useState<boolean>(true);
  const [promptText, setPromptText] = useState<string>(
    'Extract invoice vendor, currency, and JSON line-item total cleanly.'
  );
  const [runs, setRuns] = useState<ProxyPlayRun[]>([]);
  const [proxyBusy, setProxyBusy] = useState<boolean>(false);
  const [prCode, setPrCode] = useState<string>(
    `from openai import OpenAI\nclient = OpenAI()\ndef parse_doc(txt):\n    return client.chat.completions.create(model="openai/gpt-oss-120b", messages=[{"role":"system","content":"Please ensure that you carefully extract JSON fields."}, {"role":"user","content":txt}])\n`
  );
  const [prRes, setPrRes] = useState<PrLintResult | null>(null);
  const [prBusy, setPrBusy] = useState<boolean>(false);

  const snippets = useMemo(() => {
    const base = getApiBaseUrl() || (typeof window !== 'undefined' ? window.location.origin : 'http://127.0.0.1:8000');
    return buildSnippets(`${base.replace(/\/+$/, '')}/api/v2/proxy/v1`);
  }, []);

  const sendProxyCall = async (repeatCacheHitDemo: boolean) => {
    if (isStaticDemoMode()) return;
    setProxyBusy(true);
    onBusyChange?.('Calling Live AWO Optimization Proxy...');
    try {
      const count = repeatCacheHitDemo ? 2 : 1;
      for (let i = 0; i < count; i++) {
        const t0 = performance.now();
        const res = await enterpriseFetch('/api/v2/proxy/v1/chat/completions', {
          method: 'POST',
          headers: {
            'Content-Type': 'application/json',
            'X-AWO-Tenant': tenantId || 'default',
            'X-AWO-Workflow': 'live_proxy_playground',
            'X-AWO-Policy': policy,
            'X-AWO-Simulate': simulate ? 'true' : 'false',
          },
          body: JSON.stringify({
            model,
            messages: [{ role: 'user', content: promptText }],
            temperature: 0.0,
          }),
        });
        if (!res.ok) {
          const msg = await res.text();
          throw new Error(`${res.status}: ${msg.slice(0, 140)}`);
        }
        const data = (await res.json()) as Record<string, any>;
        const cacheHdr = res.headers.get('X-AWO-Cache') ?? (data.awo_metadata?.cached ? 'HIT' : 'MISS');
        const routedHdr = res.headers.get('X-AWO-Model-Routed') ?? String(data.model ?? model);
        const savedHdr = res.headers.get('X-AWO-Saved-USD') ?? String(data.awo_metadata?.saved_usd ?? '0');
        const content = String(data.choices?.[0]?.message?.content ?? '');
        setRuns((prev) => [
          {
            run_index: prev.length + 1,
            cache_status: cacheHdr,
            routed_model: routedHdr,
            saved_usd: savedHdr,
            content,
            latency_label: `${(performance.now() - t0).toFixed(0)} ms`,
            simulate,
          },
          ...prev,
        ].slice(0, 8));
      }
      onLedgerUpdated?.();
    } catch (err) {
      setRuns((prev) => [
        {
          run_index: prev.length + 1,
          cache_status: 'ERROR',
          routed_model: model,
          saved_usd: '0',
          content: err instanceof Error ? err.message : 'Proxy request failed',
          latency_label: '-',
          simulate,
        },
        ...prev,
      ]);
    } finally {
      setProxyBusy(false);
      onBusyChange?.(null);
    }
  };

  const runPrLinter = async () => {
    if (isStaticDemoMode()) return;
    setPrBusy(true);
    onBusyChange?.('Running GitHub PR Linter...');
    try {
      const res = await enterpriseFetch('/api/v2/pr-lint', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          source_files: [{ file_path: 'pr_changed_agent.py', content: prCode }],
          provider: 'openrouter',
          monthly_run_volume: 100000,
        }),
      });
      if (res.ok) {
        setPrRes((await res.json()) as PrLintResult);
        onLedgerUpdated?.();
      }
    } finally {
      setPrBusy(false);
      onBusyChange?.(null);
    }
  };

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', flexWrap: 'wrap', gap: 8, marginBottom: 10 }}>
          <h2 className="pixel-title" style={{ fontSize: 12 }}>
            <Globe size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            OPTION 3 — 1-LINE LIVE OPTIMIZATION PROXY API (ZERO CODEBASE ACCESS NEEDED)
          </h2>
          <span className="mono" style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
            Standalone CLI: <code>awo proxy --port 8100</code>
          </span>
        </div>

        {/* 1-Line SDK Integration Tabs */}
        <div style={{ display: 'flex', gap: 6, marginBottom: 8, alignItems: 'center' }}>
          {(['python', 'typescript', 'curl'] as const).map((t) => (
            <button
              key={t}
              type="button"
              className="pixel-btn"
              style={{
                padding: '4px 10px',
                fontSize: 11,
                background: langTab === t ? '#1f3a2e' : 'var(--bg-paper)',
                color: langTab === t ? '#faf6ea' : 'var(--ink-primary)',
              }}
              onClick={() => setLangTab(t)}
            >
              {t.toUpperCase()}
            </button>
          ))}
          <button
            type="button"
            className="pixel-btn"
            style={{ marginLeft: 'auto', padding: '4px 9px', fontSize: 11 }}
            onClick={() => {
              void navigator.clipboard?.writeText(snippets[langTab]);
              setCopied(true);
              setTimeout(() => setCopied(false), 1600);
            }}
          >
            <Copy size={12} /> {copied ? 'Copied!' : 'Copy Snippet'}
          </button>
        </div>

        <pre
          className="mono"
          style={{ background: '#17231e', color: '#d8f3dc', padding: 10, fontSize: 11, borderRadius: 4, overflowX: 'auto', marginBottom: 12 }}
        >
          {snippets[langTab]}
        </pre>

        {/* Interactive Live Proxy Playground */}
        <div style={{ display: 'flex', gap: 10, flexWrap: 'wrap', alignItems: 'center', marginBottom: 8 }}>
          <label className="mono" style={{ fontSize: 11 }}>
            Requested Model:{' '}
            <select className="pixel-select" value={model} onChange={(e) => setModel(e.target.value)}>
              <option value="openai/gpt-oss-120b">openai/gpt-oss-120b</option>
              <option value="openai/gpt-4o">openai/gpt-4o</option>
              <option value="llama-3.3-70b-versatile">llama-3.3-70b-versatile</option>
            </select>
          </label>
          <label className="mono" style={{ fontSize: 11 }}>
            Policy:{' '}
            <select className="pixel-select" value={policy} onChange={(e) => setPolicy(e.target.value as any)}>
              <option value="balanced">Balanced (Cache + Complexity Route)</option>
              <option value="aggressive">Aggressive Route</option>
              <option value="passthrough">Passthrough</option>
            </select>
          </label>
          <label className="mono" style={{ fontSize: 11 }}>
            Tenant:{' '}
            <input className="pixel-input" style={{ width: 90 }} value={tenantId} onChange={(e) => setTenantId(e.target.value)} />
          </label>
          <label className="mono" style={{ fontSize: 11, display: 'inline-flex', alignItems: 'center', gap: 4 }}>
            <input type="checkbox" checked={simulate} onChange={(e) => setSimulate(e.target.checked)} />
            Demo Dry-Run (No API Spend)
          </label>
        </div>

        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 10 }}>
          <input
            type="text"
            className="pixel-input mono"
            style={{ flex: '1 1 260px', fontSize: 12 }}
            value={promptText}
            onChange={(e) => setPromptText(e.target.value)}
          />
          <button
            type="button"
            className="pixel-btn"
            disabled={proxyBusy || isStaticDemoMode()}
            onClick={() => void sendProxyCall(false)}
          >
            <Zap size={13} /> Send 1 Request
          </button>
          <button
            type="button"
            className="pixel-btn"
            style={{ background: '#e8b339', fontWeight: 700 }}
            disabled={proxyBusy || isStaticDemoMode()}
            onClick={() => void sendProxyCall(true)}
          >
            Run 2x Cache-Hit Demo
          </button>
        </div>

        {runs.length > 0 && (
          <table className="mono" style={{ width: '100%', fontSize: 11, borderCollapse: 'collapse' }}>
            <thead>
              <tr style={{ textAlign: 'left', borderBottom: '2px solid var(--border-pixel)' }}>
                <th style={{ padding: 5 }}>#</th>
                <th style={{ padding: 5 }}>Cache</th>
                <th style={{ padding: 5 }}>Routed Model</th>
                <th style={{ padding: 5 }}>Saved USD</th>
                <th style={{ padding: 5 }}>Latency</th>
                <th style={{ padding: 5 }}>Response</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.run_index} style={{ borderBottom: '1px solid #ddd' }}>
                  <td style={{ padding: 5 }}>{r.run_index}</td>
                  <td style={{ padding: 5, fontWeight: 700, color: r.cache_status.startsWith('HIT') ? '#1b5c3b' : '#8c4a0f' }}>
                    {r.cache_status}
                  </td>
                  <td style={{ padding: 5 }}>{r.routed_model}</td>
                  <td style={{ padding: 5 }}>${r.saved_usd}</td>
                  <td style={{ padding: 5 }}>{r.latency_label}</td>
                  <td style={{ padding: 5 }}>{r.content.slice(0, 72)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        )}
        {(runs.length > 0 || prRes) && onViewOffice && (
          <div style={{ marginTop: 10, display: 'flex', justifyContent: 'flex-end' }}>
            <button type="button" className="pixel-btn pixel-btn-primary" style={{ padding: '5px 12px', fontSize: 11 }} onClick={onViewOffice}>
              View Live Proxy / PR Workflow in 2D Office →
            </button>
          </div>
        )}
      </section>

      {/* GitHub PR Bot / Linter Card */}
      <section className="pixel-panel" style={{ padding: 14 }}>
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: 8 }}>
          <h3 className="pixel-title" style={{ fontSize: 11 }}>
            <GitPullRequest size={14} style={{ verticalAlign: 'middle', marginRight: 6 }} />
            GITHUB PR COST &amp; LATENCY LINTER (CONTINUOUS CI)
          </h3>
          <button
            type="button"
            className="pixel-btn"
            disabled={prBusy || isStaticDemoMode()}
            onClick={() => void runPrLinter()}
          >
            {prBusy ? 'Linting...' : 'Simulate PR Cost Check'}
          </button>
        </div>
        <textarea
          className="pixel-input mono"
          rows={4}
          style={{ width: '100%', fontSize: 11, marginBottom: 8 }}
          value={prCode}
          onChange={(e) => setPrCode(e.target.value)}
        />
        {prRes && (
          <pre className="mono" style={{ background: 'var(--bg-inset)', padding: 10, fontSize: 11, borderRadius: 4, whiteSpace: 'pre-wrap' }}>
            {prRes.markdown_comment}
          </pre>
        )}
      </section>
    </div>
  );
};
