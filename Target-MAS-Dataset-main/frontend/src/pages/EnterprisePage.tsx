import React, { useEffect, useState } from 'react';
import { isStaticDemoMode } from '../services/staticMode';
import { enterpriseFetch, getStoredApiKey, wsUrl } from '../services/apiConfig';
import { AgentSkillMcpPanel } from '../components/enterprise/AgentSkillMcpPanel';
import { LivePipelineStream } from '../components/enterprise/LivePipelineStream';
import { useWorkplaceStore } from '../store/workplaceStore';
import type { ActivityEvent } from '../types/enterprise';

export const EnterprisePage: React.FC = () => {
  const { workflows, refreshDynamicSessions, setActiveTab } = useWorkplaceStore();
  const [events, setEvents] = useState<ActivityEvent[]>([]);
  const [wsConnected, setWsConnected] = useState<boolean>(false);

  useEffect(() => {
    if (isStaticDemoMode()) return;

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
          if (parsed.stage === 'session_updated') {
            const sid = typeof parsed.metrics?.session_id === 'string' ? parsed.metrics.session_id : undefined;
            void refreshDynamicSessions(sid);
          } else if (parsed.stage === 'session_deleted') {
            void refreshDynamicSessions();
          }
        } catch {
          // ignore malformed frames
        }
      };
    } catch {
      setWsConnected(false);
    }

    return () => {
      closed = true;
      ws?.close();
    };
  }, [refreshDynamicSessions]);

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 14 }}>
      <AgentSkillMcpPanel hasSession={workflows.length > 0} onViewOffice={() => setActiveTab('office')} />
      <LivePipelineStream events={events} wsConnected={wsConnected} />
    </div>
  );
};
