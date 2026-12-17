import React, { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  BookOpen,
  Download,
  Eye,
  KeyRound,
  Lock,
  LogOut,
  RefreshCw,
  Search,
  Trash2,
} from 'lucide-react';
import { apiUrl } from '../services/apiConfig';
import {
  SAMPLE_TRACE_DETAIL,
  SessionDetail,
  TraceSession,
  badgeClassForStatus,
  formatMs,
  formatTime,
  formatUsd,
} from '../components/admin/adminTraceTypes';
import { TraceConversationView } from '../components/admin/TraceConversationView';
import { CostAndEventsView, ImprovementsAndRetriesView } from '../components/admin/TraceAnalyticsView';

const ADMIN_KEY_STORAGE = 'awo_admin_key';
type InspectorTab = 'conversation' | 'improvements' | 'cost';

export const AdminTracesPage: React.FC = () => {
  const [adminKey, setAdminKey] = useState<string>(() => sessionStorage.getItem(ADMIN_KEY_STORAGE) ?? '');
  const [keyDraft, setKeyDraft] = useState<string>(() => sessionStorage.getItem(ADMIN_KEY_STORAGE) ?? '');
  const [unlocked, setUnlocked] = useState<boolean>(false);
  const [previewSample, setPreviewSample] = useState<boolean>(false);
  const [sessions, setSessions] = useState<TraceSession[]>([]);
  const [selectedId, setSelectedId] = useState<string>('');
  const [detail, setDetail] = useState<SessionDetail | null>(null);
  const [activeTab, setActiveTab] = useState<InspectorTab>('conversation');
  const [harnessFilter, setHarnessFilter] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('');
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [autoRefresh, setAutoRefresh] = useState<boolean>(false);
  const [showLegend, setShowLegend] = useState<boolean>(false);
  const [keyCatalog, setKeyCatalog] = useState<Record<string, string>>({});
  const [confirmDeleteId, setConfirmDeleteId] = useState<string>('');
  const [error, setError] = useState<string>('');
  const [loading, setLoading] = useState<boolean>(false);

  const authHeaders = useCallback(
    (key: string): Record<string, string> => (key ? { 'X-AWO-Admin-Key': key } : {}),
    []
  );

  const fetchSessions = useCallback(
    async (key: string, harness: string, status: string) => {
      setLoading(true);
      setError('');
      try {
        const qs = new URLSearchParams();
        if (harness) qs.set('harness', harness);
        if (status) qs.set('status', status);
        const res = await fetch(apiUrl(`/api/v2/admin/traces/sessions?${qs.toString()}`), {
          headers: authHeaders(key),
        });
        if (res.status === 401 || res.status === 403) {
          setUnlocked(false);
          setSessions([]);
          setDetail(null);
          if (key) setError('Invalid AWO Admin Key (HTTP 403).');
          return;
        }
        if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);
        const data = (await res.json()) as { sessions: TraceSession[] };
        const rows = data.sessions ?? [];
        setUnlocked(true);
        setSessions(rows);
        setSelectedId((prev) => (prev && rows.some((r) => r.session_id === prev) ? prev : rows[0]?.session_id ?? ''));
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      } finally {
        setLoading(false);
      }
    },
    [authHeaders]
  );

  const fetchDetail = useCallback(
    async (key: string, sid: string) => {
      if (!sid) {
        setDetail(null);
        return;
      }
      try {
        const res = await fetch(apiUrl(`/api/v2/admin/traces/sessions/${encodeURIComponent(sid)}`), {
          headers: authHeaders(key),
        });
        if (!res.ok) throw new Error((await res.text()) || `HTTP ${res.status}`);
        setDetail((await res.json()) as SessionDetail);
      } catch (e) {
        setError(e instanceof Error ? e.message : String(e));
      }
    },
    [authHeaders]
  );

  useEffect(() => {
    if (!previewSample) {
      void fetchSessions(adminKey, harnessFilter, statusFilter);
    }
  }, [adminKey, harnessFilter, statusFilter, previewSample, fetchSessions]);

  useEffect(() => {
    if (!previewSample && unlocked && selectedId) {
      void fetchDetail(adminKey, selectedId);
    }
  }, [adminKey, unlocked, selectedId, previewSample, fetchDetail]);

  useEffect(() => {
    if (!autoRefresh || previewSample || !unlocked) return;
    const id = window.setInterval(() => {
      void fetchSessions(adminKey, harnessFilter, statusFilter);
      if (selectedId) void fetchDetail(adminKey, selectedId);
    }, 5000);
    return () => window.clearInterval(id);
  }, [autoRefresh, previewSample, unlocked, adminKey, harnessFilter, statusFilter, selectedId, fetchSessions, fetchDetail]);

  const handleUnlock = (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = keyDraft.trim();
    sessionStorage.setItem(ADMIN_KEY_STORAGE, cleaned);
    setPreviewSample(false);
    setAdminKey(cleaned);
  };

  const handleLock = () => {
    sessionStorage.removeItem(ADMIN_KEY_STORAGE);
    setAdminKey('');
    setKeyDraft('');
    setUnlocked(false);
    setPreviewSample(false);
    setSessions([]);
    setDetail(null);
    setError('');
  };

  const toggleLegend = async () => {
    if (!showLegend && Object.keys(keyCatalog).length === 0 && adminKey) {
      try {
        const res = await fetch(apiUrl('/api/v2/admin/traces/keys'), { headers: authHeaders(adminKey) });
        if (res.ok) {
          const data = (await res.json()) as { keys?: Record<string, string> };
          setKeyCatalog(data.keys ?? {});
        }
      } catch {
        /* ignore optional legend fetch failures */
      }
    }
    setShowLegend((v) => !v);
  };

  const handleDelete = async (sid: string) => {
    if (confirmDeleteId !== sid) {
      setConfirmDeleteId(sid);
      return;
    }
    setConfirmDeleteId('');
    const res = await fetch(apiUrl(`/api/v2/admin/traces/sessions/${encodeURIComponent(sid)}`), {
      method: 'DELETE',
      headers: authHeaders(adminKey),
    });
    if (res.ok) {
      await fetchSessions(adminKey, harnessFilter, statusFilter);
    }
  };

  const handleExport = async (fmt: 'jsonl' | 'json') => {
    const activeDetail = previewSample ? SAMPLE_TRACE_DETAIL : detail;
    if (!activeDetail) return;
    const sid = activeDetail.session.session_id;
    let blob: Blob;
    if (fmt === 'jsonl' && !previewSample) {
      const res = await fetch(apiUrl(`/api/v2/admin/traces/sessions/${encodeURIComponent(sid)}/export`), {
        headers: authHeaders(adminKey),
      });
      blob = new Blob([await res.text()], { type: 'application/x-ndjson' });
    } else if (fmt === 'jsonl') {
      const lines = activeDetail.events.map((ev) => JSON.stringify(ev)).join('\n');
      blob = new Blob([lines], { type: 'application/x-ndjson' });
    } else {
      blob = new Blob([JSON.stringify(activeDetail, null, 2)], { type: 'application/json' });
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${sid}_traces.${fmt}`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const filteredSessions = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return sessions.filter(
      (s) => !q || s.workflow_name.toLowerCase().includes(q) || s.session_id.toLowerCase().includes(q)
    );
  }, [sessions, searchQuery]);

  const activeDetail = previewSample ? SAMPLE_TRACE_DETAIL : detail;
  const overviewStats = useMemo(() => {
    const list = previewSample ? [SAMPLE_TRACE_DETAIL.session] : filteredSessions;
    return {
      count: list.length,
      turns: list.reduce((acc, s) => acc + (s.turn_count || 0), 0),
      reiterations: list.reduce((acc, s) => acc + (s.reiteration_count || 0), 0),
      cost: list.reduce((acc, s) => acc + (s.total_awo_cost_usd || 0), 0),
      latency: list.reduce((acc, s) => acc + (s.total_latency_ms || 0), 0),
    };
  }, [previewSample, filteredSessions]);

  if (!unlocked && !previewSample) {
    return (
      <div style={{ minHeight: '100vh', display: 'grid', placeItems: 'center', padding: 20 }}>
        <div className="pixel-panel" style={{ maxWidth: 460, width: '100%', padding: 22, display: 'flex', flexDirection: 'column', gap: 14 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
            <Lock size={18} color="var(--accent-forest)" />
            <h1 className="pixel-title">AWO Admin Traceability</h1>
          </div>
          <p style={{ margin: 0, fontSize: 13, color: 'var(--ink-muted)', lineHeight: 1.5 }}>
            Owner-only console showing every MCP conversation turn, harness response, re-iteration, and AWO internal LLM/JEV cost &amp; latency.
          </p>
          {error && (
            <div className="pixel-badge pixel-badge-fail" style={{ textTransform: 'none', padding: 8, fontSize: 12 }}>
              {error}
            </div>
          )}
          <form onSubmit={handleUnlock} style={{ display: 'flex', flexDirection: 'column', gap: 10 }}>
            <label style={{ fontSize: 12, fontWeight: 700 }} htmlFor="admin-key-input">Admin Key (AWO_ADMIN_KEY)</label>
            <div style={{ display: 'flex', gap: 8 }}>
              <input
                id="admin-key-input"
                type="password"
                className="pixel-input"
                placeholder="Enter X-AWO-Admin-Key"
                value={keyDraft}
                onChange={(e) => setKeyDraft(e.target.value)}
                style={{ flex: 1 }}
              />
              <button type="submit" className="pixel-btn pixel-btn-primary">
                <KeyRound size={14} /> Unlock Dashboard
              </button>
            </div>
          </form>
          <div style={{ display: 'flex', gap: 8, justifyContent: 'space-between', flexWrap: 'wrap', paddingTop: 6 }}>
            <button type="button" className="pixel-btn pixel-btn-amber" onClick={() => setPreviewSample(true)}>
              <Eye size={14} /> Preview Example Trace
            </button>
            <a href="/" className="pixel-btn" style={{ textDecoration: 'none' }}>Back to App</a>
          </div>
        </div>
      </div>
    );
  }

  return (
    <div style={{ minHeight: '100vh', padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
      <header className="pixel-panel" style={{ padding: '10px 14px', display: 'flex', gap: 8, alignItems: 'center', flexWrap: 'wrap' }}>
        <Activity size={18} color="var(--accent-forest)" />
        <strong className="pixel-title">AWO Admin Trace Console</strong>
        {previewSample && <span className="pixel-badge pixel-badge-warn">Example Preview Mode</span>}
        <div style={{ marginLeft: 'auto', display: 'flex', gap: 8, flexWrap: 'wrap' }}>
          {previewSample ? (
            <button type="button" className="pixel-btn pixel-btn-primary" onClick={() => setPreviewSample(false)}>
              Exit Preview
            </button>
          ) : (
            <>
              <button
                type="button"
                className={`pixel-btn ${autoRefresh ? 'pixel-btn-primary' : ''}`}
                onClick={() => setAutoRefresh((v) => !v)}
              >
                Auto-Refresh (5s): {autoRefresh ? 'ON' : 'OFF'}
              </button>
              <button type="button" className="pixel-btn" onClick={() => void toggleLegend()}>
                <BookOpen size={13} /> Key Legend
              </button>
              <button
                type="button"
                className="pixel-btn"
                onClick={() => {
                  void fetchSessions(adminKey, harnessFilter, statusFilter);
                  if (selectedId) void fetchDetail(adminKey, selectedId);
                }}
              >
                <RefreshCw size={13} /> Refresh
              </button>
              <button type="button" className="pixel-btn" onClick={handleLock}>
                <LogOut size={13} /> Lock
              </button>
            </>
          )}
          <a href="/" className="pixel-btn" style={{ textDecoration: 'none' }}>Back to App</a>
        </div>
      </header>

      {error && (
        <div className="pixel-panel" style={{ padding: 10, background: 'var(--badge-fail-bg)', color: 'var(--badge-fail-fg)', fontSize: 12 }}>
          {error}
        </div>
      )}

      {showLegend && (
        <div className="pixel-panel" style={{ padding: 12 }}>
          <strong style={{ fontSize: 13 }}>Trace Key Legend</strong>
          <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(270px, 1fr))', gap: 6, marginTop: 8 }}>
            {Object.entries(keyCatalog).map(([k, desc]) => (
              <div key={k} className="pixel-panel-inset" style={{ padding: '6px 8px', fontSize: 11 }}>
                <strong className="mono">{k}</strong>: {desc}
              </div>
            ))}
          </div>
        </div>
      )}

      <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(180px, 1fr))', gap: 10 }}>
        <div className="pixel-panel" style={{ padding: 10 }}><div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Total Sessions</div><strong style={{ fontSize: 18 }}>{overviewStats.count}</strong></div>
        <div className="pixel-panel" style={{ padding: 10 }}><div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Turns / Re-iterations</div><strong style={{ fontSize: 18 }}>{overviewStats.turns} / {overviewStats.reiterations}</strong></div>
        <div className="pixel-panel" style={{ padding: 10 }}><div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>AWO Internal Cost</div><strong style={{ fontSize: 18 }}>{formatUsd(overviewStats.cost)}</strong></div>
        <div className="pixel-panel" style={{ padding: 10 }}><div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>Total Traced Latency</div><strong style={{ fontSize: 18 }}>{formatMs(overviewStats.latency)}</strong></div>
      </div>

      <div style={{ display: 'grid', gridTemplateColumns: 'minmax(260px, 310px) 1fr', gap: 12, alignItems: 'start' }}>
        <aside className="pixel-panel" style={{ padding: 10, display: 'flex', flexDirection: 'column', gap: 8 }}>
          <div style={{ display: 'flex', alignItems: 'center', gap: 6 }}>
            <Search size={14} color="var(--ink-muted)" />
            <input
              type="text"
              className="pixel-input"
              placeholder="Filter workflow or ID..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              style={{ flex: 1, fontSize: 12 }}
            />
          </div>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr', gap: 6 }}>
            <select aria-label="Harness filter" className="pixel-select" value={harnessFilter} onChange={(e) => setHarnessFilter(e.target.value)} style={{ fontSize: 11 }}>
              <option value="">All Harnesses</option>
              <option value="antigravity">antigravity</option>
              <option value="cursor">cursor</option>
              <option value="claude_code">claude_code</option>
              <option value="windsurf">windsurf</option>
              <option value="unknown">unknown</option>
            </select>
            <select aria-label="Status filter" className="pixel-select" value={statusFilter} onChange={(e) => setStatusFilter(e.target.value)} style={{ fontSize: 11 }}>
              <option value="">All Statuses</option>
              <option value="active">active</option>
              <option value="completed">completed</option>
              <option value="aborted">aborted</option>
            </select>
          </div>
          <div style={{ fontSize: 11, color: 'var(--ink-muted)' }}>
            {loading ? 'Loading sessions...' : previewSample ? 'Example Session (1)' : `Sessions (${filteredSessions.length})`}
          </div>

          {!previewSample && filteredSessions.length === 0 && !loading && (
            <div className="pixel-panel-inset" style={{ padding: 10, fontSize: 12, display: 'flex', flexDirection: 'column', gap: 8 }}>
              <span>No live sessions recorded yet.</span>
              <button type="button" className="pixel-btn pixel-btn-amber" onClick={() => setPreviewSample(true)}>
                <Eye size={13} /> Preview Example Trace
              </button>
            </div>
          )}

          {(previewSample ? [SAMPLE_TRACE_DETAIL.session] : filteredSessions).map((s) => {
            const isSelected = previewSample || selectedId === s.session_id;
            return (
              <div
                key={s.session_id}
                className="pixel-panel-inset"
                onClick={() => !previewSample && setSelectedId(s.session_id)}
                style={{
                  padding: 9,
                  cursor: 'pointer',
                  background: isSelected ? '#fffdf6' : 'var(--bg-inset)',
                  borderColor: isSelected ? 'var(--accent-forest)' : 'var(--border-pixel)',
                }}
              >
                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 6 }}>
                  <strong style={{ fontSize: 12 }}>{s.workflow_name || s.session_id}</strong>
                  <span className="pixel-badge" style={{ fontSize: 10 }}>{s.harness}</span>
                </div>
                <div style={{ display: 'flex', gap: 6, flexWrap: 'wrap', marginTop: 5, alignItems: 'center' }}>
                  <span className={badgeClassForStatus(s.status)} style={{ fontSize: 10 }}>{s.status}</span>
                  <span className="mono" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>
                    {s.turn_count}t · {s.reiteration_count}r · {formatUsd(s.total_awo_cost_usd)} · {formatMs(s.total_latency_ms)}
                  </span>
                </div>
                {!previewSample && (
                  <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginTop: 6 }}>
                    <span className="mono" style={{ fontSize: 10, color: 'var(--ink-muted)' }}>{formatTime(s.updated_at)}</span>
                    <button
                      type="button"
                      className={`pixel-btn ${confirmDeleteId === s.session_id ? 'pixel-btn-amber' : ''}`}
                      style={{ padding: '2px 6px', fontSize: 10 }}
                      onClick={(e) => {
                        e.stopPropagation();
                        void handleDelete(s.session_id);
                      }}
                    >
                      <Trash2 size={10} /> {confirmDeleteId === s.session_id ? 'Confirm Delete' : 'Delete'}
                    </button>
                  </div>
                )}
              </div>
            );
          })}
        </aside>

        <section className="pixel-panel" style={{ padding: 14, display: 'flex', flexDirection: 'column', gap: 12 }}>
          {!activeDetail ? (
            <div style={{ fontSize: 13, color: 'var(--ink-muted)' }}>
              Select a session on the left to inspect its MCP conversation, improvements, and cost breakdown.
            </div>
          ) : (
            <>
              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', alignItems: 'center' }}>
                <strong style={{ fontSize: 16 }}>{activeDetail.session.workflow_name || activeDetail.session.session_id}</strong>
                <span className="pixel-badge">Harness: {activeDetail.session.harness}</span>
                <span className="pixel-badge">AWO Cost: {formatUsd(activeDetail.session.total_awo_cost_usd)}</span>
                <span className="pixel-badge">Latency: {formatMs(activeDetail.session.total_latency_ms)}</span>
                <span className="pixel-badge pixel-badge-pass">
                  Delta: cost {activeDetail.session.measured_cost_delta_pct.toFixed(1)}% · lat {activeDetail.session.measured_latency_delta_pct.toFixed(1)}%
                </span>
                <div style={{ marginLeft: 'auto', display: 'flex', gap: 6 }}>
                  <button type="button" className="pixel-btn" style={{ fontSize: 11 }} onClick={() => void handleExport('jsonl')}>
                    <Download size={12} /> JSONL
                  </button>
                  <button type="button" className="pixel-btn" style={{ fontSize: 11 }} onClick={() => void handleExport('json')}>
                    <Download size={12} /> JSON
                  </button>
                </div>
              </div>

              <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap' }}>
                <button
                  type="button"
                  className={`pixel-btn ${activeTab === 'conversation' ? 'pixel-btn-primary' : ''}`}
                  onClick={() => setActiveTab('conversation')}
                >
                  Conversation ({activeDetail.summary.conversation_turns.length})
                </button>
                <button
                  type="button"
                  className={`pixel-btn ${activeTab === 'improvements' ? 'pixel-btn-primary' : ''}`}
                  onClick={() => setActiveTab('improvements')}
                >
                  Improvements &amp; Retries ({activeDetail.summary.iterations.length})
                </button>
                <button
                  type="button"
                  className={`pixel-btn ${activeTab === 'cost' ? 'pixel-btn-primary' : ''}`}
                  onClick={() => setActiveTab('cost')}
                >
                  Cost &amp; Events ({activeDetail.events.length})
                </button>
              </div>

              {activeTab === 'conversation' && (
                <TraceConversationView
                  harnessName={activeDetail.session.harness}
                  turns={activeDetail.summary.conversation_turns}
                />
              )}
              {activeTab === 'improvements' && (
                <ImprovementsAndRetriesView iterations={activeDetail.summary.iterations} />
              )}
              {activeTab === 'cost' && (
                <CostAndEventsView
                  costByModel={activeDetail.summary.cost_by_model}
                  latencyByKey={activeDetail.summary.latency_by_key}
                  events={activeDetail.events}
                />
              )}
            </>
          )}
        </section>
      </div>
    </div>
  );
};
