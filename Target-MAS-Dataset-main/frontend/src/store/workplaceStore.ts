import { create } from 'zustand';
import { ApiHttpError, workplaceApi } from '../services/api';
import { getStoredApiKey, wsUrl } from '../services/apiConfig';
import { clearStaticPlaybackTimers, isStaticDemoMode, runStaticExperimentPlayback } from '../services/staticMode';
import { soundEngine } from '../services/sound';
import { clearSocketResources, connectExperimentSocket } from './socketClient';
import { buildSimulationWaves, computeSimulationStep } from './traceSimulator';
import type { ActivityEvent, EnterpriseOptionId } from '../types/enterprise';
import type {
  AgentProfile, AgentRuntimeTelemetry, AgentVisualState, BaselineResponse, DynamicSessionBundle,
  ExperimentResultsResponse, ExperimentStartRequest, ExperimentStatusResponse, NavTab, OfficeEvent,
  OptimizationDimension, ReportBundleResponse, WorkflowOverviewResponse, WorkflowReviewResponse, WorkflowSummary,
} from '../types/workplace';

export { buildSimulationWaves };

export type DimensionViewMode = 'baseline' | OptimizationDimension | 'all_combined';

let simTimer: number | null = null;
let enterpriseWs: WebSocket | null = null;
let enterpriseWsOpenedAt = 0;

function clearSimTimer() {
  if (simTimer !== null) {
    window.clearInterval(simTimer);
    simTimer = null;
  }
}

function closeEnterpriseSocket() {
  if (enterpriseWs) {
    try {
      enterpriseWs.onopen = null;
      enterpriseWs.onmessage = null;
      enterpriseWs.onerror = null;
      enterpriseWs.onclose = null;
      enterpriseWs.close();
    } catch {
      // ignore close errors
    }
    enterpriseWs = null;
  }
}

export function buildInitialTelemetry(
  agents: AgentProfile[],
  baselineModel: string
): Record<string, AgentRuntimeTelemetry> {
  const out: Record<string, AgentRuntimeTelemetry> = {};
  for (const agent of agents) {
    out[agent.agent_id] = {
      agent_id: agent.agent_id, state: 'idle', current_task: 'Standing by at workstation',
      model_used: agent.model || baselineModel, latency_seconds: agent.historical_mean_latency_seconds ?? null,
      tokens_used: agent.historical_mean_tokens ?? null, cost_usd: agent.historical_mean_cost_usd ?? null,
      error_message: null, parallel_group: null, removed_fields: [], retained_fields: [],
      consolidated_into: null, prompt_compressed_pct: null, output_preview: null,
    };
  }
  return out;
}

interface WorkplaceState {
  workflows: WorkflowSummary[];
  selectedWorkflowId: string;
  activeSessionBundle: DynamicSessionBundle | null;
  overview: WorkflowOverviewResponse | null;
  baseline: BaselineResponse | null;
  reviewData: WorkflowReviewResponse | null;
  experiments: ExperimentStatusResponse[];
  activeExperimentId: string | null;
  activeExperimentStatus: ExperimentStatusResponse | null;
  activeExperimentResults: ExperimentResultsResponse | null;
  activeReportBundle: ReportBundleResponse | null;
  events: OfficeEvent[];
  enterpriseEvents: ActivityEvent[];
  agentTelemetry: Record<string, AgentRuntimeTelemetry>;
  activeTab: NavTab;
  enterpriseOption: EnterpriseOptionId;
  activeDimension: DimensionViewMode;
  comparisonMode: boolean;
  selectedAgentId: string | null;
  wsConnected: boolean;
  authRequired: boolean;
  soundMuted: boolean;
  loading: boolean;
  startingExperiment: boolean;
  approvingScope: boolean;
  error: string | null;
  simPlaying: boolean;
  simTraceIndex: number;
  simStepIndex: number;

  initialize: () => Promise<void>;
  refreshDynamicSessions: (preferSessionId?: string) => Promise<void>;
  reconnectWithApiKey: () => Promise<void>;
  selectWorkflow: (workflowId: string) => Promise<void>;
  deleteSession: (sessionId: string) => Promise<void>;
  selectExperiment: (experimentId: string) => Promise<void>;
  startExperiment: (req: ExperimentStartRequest) => Promise<ExperimentStatusResponse | null>;
  approveWorkflowScope: (selectedCandidateIds: string[], riskAcknowledgedCandidateIds: string[]) => Promise<boolean>;
  applyEvent: (ev: OfficeEvent) => void;
  setActiveTab: (tab: NavTab) => void;
  setEnterpriseOption: (opt: EnterpriseOptionId) => void;
  openConnectOption: (opt: EnterpriseOptionId) => void;
  setActiveDimension: (dim: DimensionViewMode) => void;
  setComparisonMode: (enabled: boolean) => void;
  setSelectedAgentId: (agentId: string | null) => void;
  toggleSoundMuted: () => void;
  clearError: () => void;
  disconnectSocket: () => void;
  startTraceSimulation: () => void;
  pauseTraceSimulation: () => void;
  stepTraceSimulation: () => void;
  resetTraceSimulation: () => void;
  selectSimTraceIndex: (idx: number) => void;
}

function openLiveSocket(experimentId: string, get: () => WorkplaceState, set: (partial: Partial<WorkplaceState>) => void) {
  connectExperimentSocket({
    experimentId,
    onStatusReconciled: (status) => set({ activeExperimentStatus: status }),
    onEvent: (ev) => get().applyEvent(ev),
    onConnectionChange: (wsConnected) => set({ wsConnected }),
    shouldReconnect: () => {
      const st = get().activeExperimentStatus;
      return get().activeExperimentId === experimentId && (st?.status === 'running' || st?.status === 'queued');
    },
  });
}

function openGlobalEnterpriseSocket(get: () => WorkplaceState, set: (partial: Partial<WorkplaceState>) => void) {
  closeEnterpriseSocket();
  if (isStaticDemoMode() || typeof WebSocket === 'undefined') return;
  try {
    const key = getStoredApiKey();
    const ws = new WebSocket(wsUrl('/ws/enterprise', key ? { api_key: key } : undefined));
    enterpriseWs = ws;
    enterpriseWsOpenedAt = Date.now();
    ws.onopen = () => { if (enterpriseWs === ws) set({ wsConnected: true, authRequired: false }); };
    ws.onerror = () => { if (enterpriseWs === ws) set({ wsConnected: false }); };
    ws.onclose = (ev) => {
      if (enterpriseWs === ws) set({ wsConnected: false, authRequired: ev.code === 1008 ? true : get().authRequired });
    };
    ws.onmessage = (msg) => {
      try {
        const parsed = JSON.parse(String(msg.data)) as ActivityEvent & { event_type?: string };
        if (parsed.event_type === 'heartbeat' || !parsed.event_id) return;
        const cur = get();
        if (!cur.enterpriseEvents.some((e) => e.event_id === parsed.event_id)) {
          const nextEnterprise = [...cur.enterpriseEvents, parsed].slice(-120);
          const officeEv: OfficeEvent = {
            event_id: parsed.event_id,
            experiment_id: parsed.session_id || 'dynamic',
            timestamp: new Date((parsed.created_at || Date.now() / 1000) * 1000).toISOString(),
            event_type: parsed.stage || parsed.source || 'activity',
            agent_id: (parsed.metrics?.agent_id as string | undefined) ?? null,
            payload: { summary: parsed.detail ? `${parsed.title} — ${parsed.detail}` : parsed.title, ...(parsed.metrics || {}) },
          };
          set({
            enterpriseEvents: nextEnterprise,
            events: cur.events.some((e) => e.event_id === officeEv.event_id) ? cur.events : [...cur.events, officeEv].slice(-250),
          });
        }
        const isLiveNew = (parsed.created_at || 0) * 1000 >= enterpriseWsOpenedAt - 2000;
        if (parsed.stage === 'session_updated' && parsed.metrics?.session_id && isLiveNew) {
          const sid = String(parsed.metrics.session_id);
          void get().refreshDynamicSessions(sid).then(() => {
            const aid = parsed.metrics?.agent_id as string | undefined;
            if (!aid) return;
            const tel = { ...get().agentTelemetry };
            if (tel[aid]) {
              tel[aid] = {
                ...tel[aid],
                state: 'completed',
                model_used: (parsed.metrics?.routed_model as string) || tel[aid].model_used,
                latency_seconds: typeof parsed.metrics?.latency_ms === 'number' ? Number((parsed.metrics.latency_ms / 1000).toFixed(3)) : tel[aid].latency_seconds,
                current_task: `${parsed.metrics?.cache_status || 'LIVE'} (${parsed.metrics?.routed_model || ''})`,
                speech_bubble: String(parsed.metrics?.cache_status || 'SYNC'),
              };
              set({ agentTelemetry: tel });
            }
          });
        } else if (parsed.stage === 'session_deleted' && isLiveNew) {
          void get().refreshDynamicSessions();
        }
      } catch {
        // ignore malformed frames
      }
    };
  } catch {
    set({ wsConnected: false });
  }
}

export const useWorkplaceStore = create<WorkplaceState>((set, get) => ({
  workflows: [],
  selectedWorkflowId: '',
  activeSessionBundle: null,
  overview: null,
  baseline: null,
  reviewData: null,
  experiments: [],
  activeExperimentId: null,
  activeExperimentStatus: null,
  activeExperimentResults: null,
  activeReportBundle: null,
  events: [],
  enterpriseEvents: [],
  agentTelemetry: {},
  activeTab: 'enterprise',
  enterpriseOption: 'skill_mcp',
  activeDimension: 'all_combined',
  comparisonMode: false,
  selectedAgentId: null,
  wsConnected: false,
  authRequired: false,
  soundMuted: true,
  loading: false,
  startingExperiment: false,
  approvingScope: false,
  error: null,
  simPlaying: false,
  simTraceIndex: 0,
  simStepIndex: -1,

  initialize: async () => {
    set({ loading: true, error: null });
    openGlobalEnterpriseSocket(get, set);
    await get().refreshDynamicSessions();
  },

  reconnectWithApiKey: async () => {
    set({ loading: true, error: null, authRequired: false });
    openGlobalEnterpriseSocket(get, set);
    await get().refreshDynamicSessions();
  },

  refreshDynamicSessions: async (preferSessionId?: string) => {
    try {
      const sessions = await workplaceApi.listDynamicSessions();
      if (!Array.isArray(sessions)) {
        set({ loading: false });
        return;
      }
      set({ workflows: sessions, authRequired: false });
      if (sessions.length === 0) {
        set({
          selectedWorkflowId: '', activeSessionBundle: null, overview: null, baseline: null,
          reviewData: null, experiments: [], activeExperimentId: null, activeExperimentStatus: null,
          activeExperimentResults: null, activeReportBundle: null, agentTelemetry: {}, selectedAgentId: null,
          activeTab: 'enterprise', loading: false,
        });
        return;
      }
      const curSelected = get().selectedWorkflowId;
      if (!curSelected && get().activeTab === 'enterprise') {
        set({ activeTab: 'office' });
      }
      const targetId =
        (preferSessionId && sessions.some((s) => s.workflow_id === preferSessionId) ? preferSessionId : undefined) ||
        (curSelected && sessions.some((s) => s.workflow_id === curSelected) ? curSelected : undefined) ||
        sessions[0].workflow_id;
      await get().selectWorkflow(targetId);
    } catch (err: any) {
      if (err instanceof ApiHttpError && err.status === 401) {
        set({ loading: false, authRequired: true, error: null });
        return;
      }
      set({ loading: false, error: err?.message || 'Failed to connect to AWO Dynamic Workplace API.' });
    }
  },

  selectWorkflow: async (workflowId: string) => {
    clearSocketResources();
    clearStaticPlaybackTimers();
    clearSimTimer();
    const isSame = get().selectedWorkflowId === workflowId && Boolean(get().overview);
    set({ loading: !isSame, error: null, selectedWorkflowId: workflowId });
    try {
      const bundle = await workplaceApi.getDynamicSession(workflowId);
      const statusObj: ExperimentStatusResponse = {
        experiment_id: bundle.session_id, workflow_id: bundle.workflow_id,
        experiment_type: `${bundle.source}_dynamic_analysis`, status: 'completed',
        has_results: true, current_phase: bundle.source,
      };
      set({
        selectedWorkflowId: bundle.session_id,
        activeSessionBundle: bundle,
        overview: bundle.overview,
        baseline: bundle.baseline,
        reviewData: bundle.review,
        experiments: [statusObj],
        activeExperimentId: bundle.session_id,
        activeExperimentStatus: statusObj,
        activeExperimentResults: bundle.results,
        activeReportBundle: bundle.report_bundle,
        agentTelemetry: buildInitialTelemetry(bundle.overview.agents, bundle.overview.baseline_model),
        selectedAgentId:
          get().selectedAgentId && bundle.overview.agents.some((a) => a.agent_id === get().selectedAgentId)
            ? get().selectedAgentId
            : (bundle.overview.agents[0]?.agent_id ?? null),
        simPlaying: false,
        simTraceIndex: 0,
        simStepIndex: -1,
        loading: false,
        authRequired: false,
      });
    } catch (err: any) {
      set({ loading: false, error: err?.message || `Failed to load dynamic codebase session ${workflowId}.` });
    }
  },

  deleteSession: async (sessionId: string) => {
    try {
      await workplaceApi.deleteDynamicSession(sessionId);
      const nextList = get().workflows.filter((w) => w.workflow_id !== sessionId);
      set({ workflows: nextList });
      if (get().selectedWorkflowId === sessionId) {
        set({ selectedWorkflowId: '' });
        await get().refreshDynamicSessions();
      }
    } catch (err: any) {
      set({ error: err?.message || `Failed to delete session ${sessionId}.` });
    }
  },

  selectExperiment: async (experimentId: string) => {
    clearSocketResources();
    clearStaticPlaybackTimers();
    set({ activeExperimentId: experimentId, wsConnected: false });
    try {
      const status = await workplaceApi.getExperimentStatus(experimentId);
      set({ activeExperimentStatus: status });
      const overview = get().overview;
      if (overview) set({ agentTelemetry: buildInitialTelemetry(overview.agents, overview.baseline_model) });
      const evs = await workplaceApi.getExperimentEvents(experimentId).catch(() => []);
      for (const ev of evs) get().applyEvent(ev);
      if (status.has_results || status.status === 'completed' || Boolean(status.json_report_path)) {
        const [results, reports] = await Promise.all([
          workplaceApi.getExperimentResults(experimentId).catch(() => null),
          workplaceApi.getReportBundle(experimentId).catch(() => null),
        ]);
        set({ activeExperimentResults: results, activeReportBundle: reports });
      }
      if (status.status === 'running' || status.status === 'queued') openLiveSocket(experimentId, get, set);
    } catch (err: any) {
      set({ error: err?.message || `Failed to load experiment ${experimentId}.` });
    }
  },

  startExperiment: async (req: ExperimentStartRequest) => {
    set({ startingExperiment: true, error: null });
    try {
      const created = await workplaceApi.startExperiment(req);
      const overview = get().overview;
      set((s) => ({
        startingExperiment: false,
        experiments: [created, ...s.experiments.filter((e) => e.experiment_id !== created.experiment_id)],
        activeExperimentId: created.experiment_id, activeExperimentStatus: created,
        activeExperimentResults: null, activeReportBundle: null, events: [],
        agentTelemetry: overview ? buildInitialTelemetry(overview.agents, overview.baseline_model) : s.agentTelemetry,
      }));
      if (isStaticDemoMode()) {
        runStaticExperimentPlayback(
          created.experiment_id, overview, (ev) => get().applyEvent(ev),
          (nextStatus) => set((s) => ({ activeExperimentStatus: nextStatus, experiments: s.experiments.map((e) => (e.experiment_id === nextStatus.experiment_id ? nextStatus : e)) })),
          async () => {
            if (get().activeExperimentId !== created.experiment_id) return;
            const [results, reports] = await Promise.all([
              workplaceApi.getExperimentResults(created.experiment_id).catch(() => null),
              workplaceApi.getReportBundle(created.experiment_id).catch(() => null),
            ]);
            set({ activeExperimentResults: results, activeReportBundle: reports });
          }
        );
      } else {
        openLiveSocket(created.experiment_id, get, set);
      }
      return created;
    } catch (err: any) {
      set({ startingExperiment: false, error: err?.message || 'Failed to start experiment.' });
      return null;
    }
  },

  approveWorkflowScope: async (selectedCandidateIds: string[], riskAcknowledgedCandidateIds: string[]) => {
    const wfId = get().selectedWorkflowId || get().overview?.workflow_id;
    if (!wfId) return false;
    set({ approvingScope: true, error: null });
    try {
      const bundle = await workplaceApi.approveDynamicSessionScope(wfId, {
        selected_candidate_ids: selectedCandidateIds, risk_acknowledged_candidate_ids: riskAcknowledgedCandidateIds,
      });
      const sessions = await workplaceApi.listDynamicSessions().catch(() => get().workflows);
      set({
        workflows: Array.isArray(sessions) ? sessions : get().workflows,
        activeSessionBundle: bundle, overview: bundle.overview, reviewData: bundle.review,
        activeExperimentResults: bundle.results, activeReportBundle: bundle.report_bundle, approvingScope: false,
      });
      return true;
    } catch (err: any) {
      set({ approvingScope: false, error: err?.message || 'Failed to approve optimization scope.' });
      return false;
    }
  },

  applyEvent: (ev: OfficeEvent) => {
    if (!ev || ev.event_type === 'heartbeat') return;
    const state = get();
    if (state.events.some((existing) => existing.event_id === ev.event_id)) return;
    soundEngine.playEventCue(ev.event_type);
    const nextEvents = [...state.events, ev].slice(-250);
    const nextTelemetry = { ...state.agentTelemetry };
    const aid = ev.agent_id || (ev.payload?.agent_id as string | undefined);
    const ensureEntry = (id: string): AgentRuntimeTelemetry => nextTelemetry[id] ?? { agent_id: id, state: 'idle', current_task: 'Active in office' };

    if (ev.event_type === 'agent_parallel_started' && Array.isArray(ev.payload?.agent_ids)) {
      const groupIdx = Number(ev.payload?.group_index ?? 1);
      for (const pid of ev.payload.agent_ids as string[]) {
        nextTelemetry[pid] = { ...ensureEntry(pid), state: 'parallel_working', parallel_group: groupIdx, current_task: `Parallel stage ${groupIdx}`, speech_bubble: `Parallel stage ${groupIdx}` };
      }
    } else if (aid) {
      const cur = ensureEntry(aid);
      const stateMap: Record<string, AgentVisualState> = {
        agent_started: 'working', llm_request_started: 'working', agent_thinking: 'thinking',
        agent_completed: 'completed', llm_request_completed: 'completed', agent_failed: 'failed',
      };
      nextTelemetry[aid] = {
        ...cur,
        state: stateMap[ev.event_type] ?? cur.state,
        model_used: (ev.payload?.model as string) || cur.model_used,
        latency_seconds: typeof ev.payload?.latency_seconds === 'number' ? ev.payload.latency_seconds : cur.latency_seconds,
        tokens_used: typeof ev.payload?.total_tokens === 'number' ? ev.payload.total_tokens : cur.tokens_used,
        error_message: ev.event_type === 'agent_failed' ? String(ev.payload?.error || 'Execution error') : cur.error_message,
        current_task: (ev.payload?.summary as string) || (ev.event_type === 'llm_request_started' ? `LLM call (${ev.payload?.model || 'live'})` : ev.event_type === 'agent_completed' ? `Finished (${ev.payload?.latency_seconds ?? '?'}s)` : ev.event_type === 'agent_failed' ? `Failed: ${ev.payload?.error || 'error'}` : cur.current_task),
        speech_bubble: ev.event_type === 'llm_request_started' ? `Calling (${ev.payload?.model || ''})` : ev.event_type === 'agent_completed' ? `Done in ${ev.payload?.latency_seconds ?? '?'}s` : ev.event_type === 'agent_failed' ? 'Run blocked!' : cur.speech_bubble,
      };
    }
    set({ events: nextEvents, agentTelemetry: nextTelemetry });
  },

  setActiveTab: (activeTab) => set({ activeTab }),
  setEnterpriseOption: (enterpriseOption) => set({ enterpriseOption }),
  openConnectOption: (enterpriseOption) => set({ enterpriseOption, activeTab: 'enterprise' }),
  setActiveDimension: (activeDimension) => set({ activeDimension }),
  setComparisonMode: (comparisonMode) => set({ comparisonMode }),
  setSelectedAgentId: (selectedAgentId) => set({ selectedAgentId }),
  toggleSoundMuted: () => set((s) => { const next = !s.soundMuted; soundEngine.setMuted(next); return { soundMuted: next }; }),
  clearError: () => set({ error: null }),
  disconnectSocket: () => {
    clearSocketResources();
    closeEnterpriseSocket();
    clearStaticPlaybackTimers();
    clearSimTimer();
    set({ wsConnected: false, simPlaying: false });
  },

  selectSimTraceIndex: (idx: number) => {
    clearSimTimer();
    const overview = get().overview;
    set({ simPlaying: false, simTraceIndex: Math.max(0, idx), simStepIndex: -1, agentTelemetry: overview ? buildInitialTelemetry(overview.agents, overview.baseline_model) : {} });
  },

  resetTraceSimulation: () => {
    clearSimTimer();
    const overview = get().overview;
    set({ simPlaying: false, simStepIndex: -1, agentTelemetry: overview ? buildInitialTelemetry(overview.agents, overview.baseline_model) : {} });
  },

  pauseTraceSimulation: () => { clearSimTimer(); set({ simPlaying: false }); },

  stepTraceSimulation: () => {
    const state = get();
    const overview = state.overview;
    if (!overview || overview.agents.length === 0) return;
    const traces = (state.baseline?.traces && state.baseline.traces.length > 0 ? state.baseline.traces : state.baseline?.replay_traces) || [];
    const activeTrace = traces[state.simTraceIndex] || null;
    const nextStep = state.simStepIndex + 1;
    const baseTelemetry = buildInitialTelemetry(overview.agents, overview.baseline_model);
    const { waves, nextTelemetry, replayEvents } = computeSimulationStep({ overview, activeTrace, activeDimension: state.activeDimension, simTraceIndex: state.simTraceIndex, nextStep, baseTelemetry });
    if (nextStep > waves.length) { clearSimTimer(); set({ simPlaying: false }); return; }
    if (nextStep === waves.length) clearSimTimer();
    const deduped = [...state.events];
    for (const ev of replayEvents) if (!deduped.some((x) => x.event_id === ev.event_id)) deduped.push(ev);
    set({ simStepIndex: nextStep, simPlaying: nextStep >= waves.length ? false : state.simPlaying, agentTelemetry: nextTelemetry, events: deduped.slice(-250) });
  },

  startTraceSimulation: () => {
    clearSimTimer();
    const state = get();
    const waves = state.overview ? buildSimulationWaves(state.overview, state.activeDimension) : [];
    if (state.simStepIndex >= waves.length) get().resetTraceSimulation();
    set({ simPlaying: true });
    get().stepTraceSimulation();
    simTimer = window.setInterval(() => { if (!get().simPlaying) { clearSimTimer(); return; } get().stepTraceSimulation(); }, 1150);
  },
}));
