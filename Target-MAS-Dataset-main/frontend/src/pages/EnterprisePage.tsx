import React, { useCallback, useEffect, useState } from 'react';
import { UploadCloud, Bot, Globe, KeyRound } from 'lucide-react';
import { isStaticDemoMode } from '../services/staticMode';
import { enterpriseFetch, getStoredApiKey, setStoredApiKey, wsUrl } from '../services/apiConfig';
import { DropAnythingPanel } from '../components/enterprise/DropAnythingPanel';
import { AgentSkillMcpPanel } from '../components/enterprise/AgentSkillMcpPanel';
import { ProxyAndPrPanel } from '../components/enterprise/ProxyAndPrPanel';
import { LivePipelineStream } from '../components/enterprise/LivePipelineStream';
import { useWorkplaceStore } from '../store/workplaceStore';
import type {
  ActivityEvent,
  EnterpriseOptionId,
  PipelineStep,
  PoolResponse,
  SavingsResponse,
} from '../types/enterprise';

const OPTION_CARDS: { id: EnterpriseOptionId; title: string; subtitle: string; icon: React.ReactNode }[] = [
  {
    id: 'drop',
    title: 'Option 1: Drop Anything',
    subtitle: 'Upload any repo, .zip, notebook, prompt, or OTel/CSV/JSON traces',
    icon: <UploadCloud size={18} />,
  },
  {
    id: 'skill_mcp',
    title: 'Option 2: Coding Agent Skill + MCP',
    subtitle: 'Attach to Antigravity / Cursor / Claude Code — code stays private',
    icon: <Bot size={18} />,
  },
  {
    id: 'proxy_pr',
    title: 'Option 3: 1-Line Live Proxy & PR Bot',
    subtitle: 'Route OpenAI/Groq SDK calls live + SHA-256 gain-share ledger',
    icon: <Globe size={18} />,
  },
];

export const EnterprisePage: React.FC = () => {
  const { enterpriseOption, setEnterpriseOption, refreshDynamicSessions, setActiveTab } = useWorkplaceStore();
  const [activeOption, setActiveOption] = useState<EnterpriseOptionId>(enterpriseOption || 'drop');
  useEffect(() => {
    setActiveOption(enterpriseOption || 'drop');
  }, [enterpriseOption]);
  const [pool, setPool] = useState<PoolResponse | null>(null);
  const [savings, setSavings] = useState<SavingsResponse | null>(null);
  const [events, setEvents] = useState<ActivityEvent[]>([]);
  const [pipelineSteps, setPipelineSteps] = useState<PipelineStep[]>([]);
  const [wsConnected, setWsConnected] = useState<boolean>(false);
  const [busyLabel, setBusyLabel] = useState<string | null>(null);
  const [apiKeyInput, setApiKeyInput] = useState<string>(() => getStoredApiKey());
  const [authNeeded, setAuthNeeded] = useState<boolean>(false);
  const [authNonce, setAuthNonce] = useState<number>(0);

  const refreshStatusAndLedger = useCallback(() => {
    if (isStaticDemoMode()) return;
    void Promise.all([
      enterpriseFetch('/api/v2/pool').then(async (r) => {
        if (r.status === 401) setAuthNeeded(true);
        return r.ok ? r.json() : null;
      }),
      enterpriseFetch('/api/v2/savings').then(async (r) => {
        if (r.status === 401) setAuthNeeded(true);
        return r.ok ? r.json() : null;
      }),
    ])
      .then(([pData, sData]) => {
        if (pData) {
          setPool(pData as PoolResponse);
          setAuthNeeded(false);
        }
        if (sData) setSavings(sData as SavingsResponse);
      })
      .catch(() => {});
  }, []);

  useEffect(() => {
    if (isStaticDemoMode()) {
      setPool({
        active_provider: 'openrouter',
        groq_pool: { total_slots: 20, healthy_slots: 20, slots: [] },
        openrouter: { configured: true, masked_key: 'sk-o...demo', default_model: 'openai/gpt-oss-120b' },
      });
      setSavings({
        summary: {
          tenant_id: 'default',
          total_events: 0,
          total_tokens_saved: 0,
          total_baseline_cost_usd: 0,
          total_optimized_cost_usd: 0,
          total_saved_usd: 0,
          effective_savings_pct: 0,
          chain_integrity: { valid: true, entries_checked: 0 },
        },
        invoice: {
          verified_savings_usd: 0,
          gain_share_pct: 20,
          gain_share_fee_usd: 0,
          net_customer_retained_usd: 0,
          chain_verified: true,
        },
      });
      return;
    }

    refreshStatusAndLedger();
    void enterpriseFetch('/api/v2/activity?limit=40')
      .then((r) => (r.ok ? r.json() : null))
      .then((d) => {
        if (d?.events) setEvents(d.events as ActivityEvent[]);
      })
      .catch(() => {});

    let closed = false;
    let ws: WebSocket | null = null;
    try {
      const storedKey = getStoredApiKey();
      ws = new WebSocket(wsUrl('/ws/enterprise', storedKey ? { api_key: storedKey } : undefined));
      ws.onopen = () => {
        if (!closed) setWsConnected(true);
      };
      ws.onclose = () => {
        if (!closed) setWsConnected(false);
      };
      ws.onerror = () => {
        if (!closed) setWsConnected(false);
      };
      ws.onmessage = (msg) => {
        try {
          const parsed = JSON.parse(String(msg.data)) as ActivityEvent & { event_type?: string };
          if (parsed.event_type === 'heartbeat' || !parsed.event_id) return;
          setEvents((prev) => {
            if (prev.some((e) => e.event_id === parsed.event_id)) return prev;
            return [...prev, parsed].slice(-120);
          });
        } catch {
          // ignore malformed heartbeat
        }
      };
    } catch {
      setWsConnected(false);
    }

    return () => {
      closed = true;
      ws?.close();
    };
  }, [refreshStatusAndLedger, authNonce]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      {(authNeeded || Boolean(apiKeyInput)) && !isStaticDemoMode() && (
        <section
          className="pixel-panel mono"
          style={{
            padding: '8px 12px',
            background: authNeeded ? 'var(--badge-warn-bg)' : 'var(--bg-inset)',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            flexWrap: 'wrap',
            fontSize: 11,
          }}
        >
          <KeyRound size={14} color="#8c4a0f" />
          <strong>{authNeeded ? 'AWO_API_KEY Required (Hosted Security):' : 'AWO_API_KEY:'}</strong>
          <input
            type="password"
            className="pixel-input mono"
            style={{ width: 240, fontSize: 11 }}
            placeholder="Paste AWO_API_KEY for hosted backend"
            value={apiKeyInput}
            onChange={(e) => setApiKeyInput(e.target.value)}
          />
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '4px 10px', fontSize: 11 }}
            onClick={() => {
              setStoredApiKey(apiKeyInput);
              setAuthNonce((n) => n + 1);
            }}
          >
            Save &amp; Reconnect
          </button>
        </section>
      )}
      {/* Top KPI Row */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(260px, 1fr))', gap: 14 }}>
        <section className="pixel-panel" style={{ padding: 12 }}>
          <h2 className="pixel-title" style={{ fontSize: 12, marginBottom: 8 }}>
            PROVIDER POOL &amp; CONFIG STATUS
          </h2>
          <div className="mono" style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div>
              Active Provider: <strong>{pool?.active_provider ?? 'openrouter'}</strong>
            </div>
            <div>
              Dataset Groq Pool:{' '}
              <strong>
                {pool?.groq_pool.healthy_slots ?? 0} / {pool?.groq_pool.total_slots ?? 0} slots healthy
              </strong>
            </div>
            <div>
              Optimizer OpenRouter:{' '}
              <strong>{pool?.openrouter.configured ? `Configured (${pool.openrouter.masked_key})` : 'Standby'}</strong>
            </div>
          </div>
        </section>

        <section className="pixel-panel" style={{ padding: 12 }}>
          <h2 className="pixel-title" style={{ fontSize: 12, marginBottom: 8 }}>
            VERIFIED SHA-256 SAVINGS LEDGER
          </h2>
          <div className="mono" style={{ fontSize: 12, display: 'flex', flexDirection: 'column', gap: 4 }}>
            <div>
              Verified Savings:{' '}
              <strong>${(savings?.summary.total_saved_usd ?? 0).toFixed(4)}</strong> (
              {savings?.summary.effective_savings_pct ?? 0}%)
            </div>
            <div>
              Ledger Chain Integrity:{' '}
              <strong>{savings?.summary.chain_integrity.valid ? 'VERIFIED' : 'BROKEN'}</strong> (
              {savings?.summary.chain_integrity.entries_checked ?? 0} entries)
            </div>
            <div>
              Gain-Share Fee ({savings?.invoice.gain_share_pct ?? 20}%):{' '}
              <strong>${(savings?.invoice.gain_share_fee_usd ?? 0).toFixed(4)}</strong>
            </div>
          </div>
        </section>
      </div>

      {/* 3 Option Cards */}
      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(240px, 1fr))', gap: 12 }}>
        {OPTION_CARDS.map((card) => {
          const active = activeOption === card.id;
          return (
            <button
              key={card.id}
              type="button"
              className="pixel-panel"
              onClick={() => {
                setActiveOption(card.id);
                setEnterpriseOption(card.id);
              }}
              style={{
                padding: 12,
                textAlign: 'left',
                cursor: 'pointer',
                background: active ? '#e8b339' : 'var(--bg-paper)',
                color: '#1f3a2e',
                display: 'flex',
                flexDirection: 'column',
                gap: 6,
              }}
            >
              <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
                {card.icon}
                <span className="pixel-title" style={{ fontSize: 11 }}>
                  {card.title}
                </span>
              </div>
              <div className="mono" style={{ fontSize: 11, color: active ? '#1f3a2e' : 'var(--ink-muted)' }}>
                {card.subtitle}
              </div>
            </button>
          );
        })}
      </div>

      {/* Active Option Workspace */}
      {activeOption === 'drop' && (
        <DropAnythingPanel
          onBusyChange={setBusyLabel}
          onDropCompleted={(res) => {
            if (res.pipeline_steps) setPipelineSteps(res.pipeline_steps);
            refreshStatusAndLedger();
            void refreshDynamicSessions(res.session_id);
          }}
          onViewOffice={() => setActiveTab('office')}
        />
      )}
      {activeOption === 'skill_mcp' && (
        <AgentSkillMcpPanel
          onBusyChange={setBusyLabel}
          onVerified={() => {
            void refreshDynamicSessions();
          }}
          onViewOffice={() => setActiveTab('office')}
        />
      )}
      {activeOption === 'proxy_pr' && (
        <ProxyAndPrPanel
          onBusyChange={setBusyLabel}
          onLedgerUpdated={() => {
            refreshStatusAndLedger();
            void refreshDynamicSessions();
          }}
          onViewOffice={() => setActiveTab('office')}
        />
      )}

      {/* Persistent Live Pipeline & Activity Stream */}
      <LivePipelineStream
        events={events}
        pipelineSteps={pipelineSteps}
        wsConnected={wsConnected}
        busyLabel={busyLabel}
      />
    </div>
  );
};
