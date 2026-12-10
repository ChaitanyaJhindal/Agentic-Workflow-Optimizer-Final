import type {
  AgentProfile,
  ApproveScopeRequest,
  BaselineResponse,
  DynamicSessionBundle,
  ExperimentResultsResponse,
  ExperimentStartRequest,
  ExperimentStatusResponse,
  OfficeEvent,
  ReportBundleResponse,
  WorkflowOverviewResponse,
  WorkflowReviewResponse,
  WorkflowSummary,
} from '../types/workplace';
import { isStaticDemoMode, staticWorkplaceApi } from './staticMode';
import { apiUrl, getAuthHeaders, wsUrl } from './apiConfig';

export class ApiHttpError extends Error {
  status: number;
  constructor(status: number, detail: string) {
    super(detail);
    this.status = status;
  }
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(apiUrl(url), {
    headers: {
      'Content-Type': 'application/json',
      ...getAuthHeaders(),
      ...(init?.headers ?? {}),
    },
    ...init,
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      if (body?.detail) {
        detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
      }
    } catch {
      // keep default HTTP status message
    }
    throw new ApiHttpError(res.status, detail);
  }
  return (await res.json()) as T;
}

const liveWorkplaceApi = {
  getHealth: () => requestJson<{ status: string; service: string }>('/api/health'),
  listWorkflows: () => requestJson<WorkflowSummary[]>('/api/workflows'),
  getWorkflowOverview: (workflowId: string) =>
    requestJson<WorkflowOverviewResponse>(`/api/workflows/${encodeURIComponent(workflowId)}/overview`),
  getWorkflowBaseline: (workflowId: string, maxTraces = 10) =>
    requestJson<BaselineResponse>(
      `/api/workflows/${encodeURIComponent(workflowId)}/baseline?max_traces=${maxTraces}`
    ),
  getWorkflowReview: (workflowId: string) =>
    requestJson<WorkflowReviewResponse>(`/api/workflows/${encodeURIComponent(workflowId)}/review`),
  approveWorkflowScope: (workflowId: string, payload: ApproveScopeRequest) =>
    requestJson<Record<string, any>>(`/api/workflows/${encodeURIComponent(workflowId)}/approve`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getWorkflowAgents: (workflowId: string) =>
    requestJson<AgentProfile[]>(`/api/agents/${encodeURIComponent(workflowId)}`),
  listExperiments: (workflowId?: string) =>
    requestJson<ExperimentStatusResponse[]>(
      workflowId ? `/api/experiments?workflow_id=${encodeURIComponent(workflowId)}` : '/api/experiments'
    ),
  startExperiment: (payload: ExperimentStartRequest) =>
    requestJson<ExperimentStatusResponse>('/api/experiments/start', {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  getExperimentStatus: (experimentId: string) =>
    requestJson<ExperimentStatusResponse>(`/api/experiments/${encodeURIComponent(experimentId)}`),
  getExperimentResults: (experimentId: string) =>
    requestJson<ExperimentResultsResponse>(
      `/api/experiments/${encodeURIComponent(experimentId)}/results`
    ),
  getExperimentEvents: (experimentId: string) =>
    requestJson<OfficeEvent[]>(`/api/experiments/${encodeURIComponent(experimentId)}/events`),
  getReportBundle: (experimentId: string) =>
    requestJson<ReportBundleResponse>(`/api/reports/${encodeURIComponent(experimentId)}`),
  listDynamicSessions: () => requestJson<WorkflowSummary[]>('/api/v2/sessions'),
  getDynamicSession: (sessionId: string) =>
    requestJson<DynamicSessionBundle>(`/api/v2/sessions/${encodeURIComponent(sessionId)}`),
  approveDynamicSessionScope: (sessionId: string, payload: ApproveScopeRequest) =>
    requestJson<DynamicSessionBundle>(`/api/v2/sessions/${encodeURIComponent(sessionId)}/approve`, {
      method: 'POST',
      body: JSON.stringify(payload),
    }),
  deleteDynamicSession: (sessionId: string) =>
    requestJson<{ deleted: boolean; session_id: string }>(`/api/v2/sessions/${encodeURIComponent(sessionId)}`, {
      method: 'DELETE',
    }),
};

export const workplaceApi = {
  getHealth: () =>
    isStaticDemoMode() ? staticWorkplaceApi.getHealth() : liveWorkplaceApi.getHealth(),
  listWorkflows: () =>
    isStaticDemoMode() ? staticWorkplaceApi.listWorkflows() : liveWorkplaceApi.listWorkflows(),
  getWorkflowOverview: (workflowId: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getWorkflowOverview(workflowId)
      : liveWorkplaceApi.getWorkflowOverview(workflowId),
  getWorkflowBaseline: (workflowId: string, maxTraces = 10) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getWorkflowBaseline(workflowId)
      : liveWorkplaceApi.getWorkflowBaseline(workflowId, maxTraces),
  getWorkflowReview: (workflowId: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getWorkflowReview(workflowId)
      : liveWorkplaceApi.getWorkflowReview(workflowId),
  approveWorkflowScope: (workflowId: string, payload: ApproveScopeRequest) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.approveWorkflowScope(workflowId, payload)
      : liveWorkplaceApi.approveWorkflowScope(workflowId, payload),
  getWorkflowAgents: (workflowId: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getWorkflowAgents(workflowId)
      : liveWorkplaceApi.getWorkflowAgents(workflowId),
  listExperiments: (workflowId?: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.listExperiments(workflowId)
      : liveWorkplaceApi.listExperiments(workflowId),
  startExperiment: (payload: ExperimentStartRequest) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.startExperiment(payload)
      : liveWorkplaceApi.startExperiment(payload),
  getExperimentStatus: (experimentId: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getExperimentStatus(experimentId)
      : liveWorkplaceApi.getExperimentStatus(experimentId),
  getExperimentResults: (experimentId: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getExperimentResults(experimentId)
      : liveWorkplaceApi.getExperimentResults(experimentId),
  getExperimentEvents: (experimentId: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getExperimentEvents(experimentId)
      : liveWorkplaceApi.getExperimentEvents(experimentId),
  getReportBundle: (experimentId: string) =>
    isStaticDemoMode()
      ? staticWorkplaceApi.getReportBundle(experimentId)
      : liveWorkplaceApi.getReportBundle(experimentId),
  listDynamicSessions: async () =>
    isStaticDemoMode() ? [] : liveWorkplaceApi.listDynamicSessions(),
  getDynamicSession: async (sessionId: string) => {
    if (isStaticDemoMode()) throw new Error('Dynamic sessions require live API mode.');
    return liveWorkplaceApi.getDynamicSession(sessionId);
  },
  approveDynamicSessionScope: async (sessionId: string, payload: ApproveScopeRequest) => {
    if (isStaticDemoMode()) throw new Error('Dynamic scope approval requires live API mode.');
    return liveWorkplaceApi.approveDynamicSessionScope(sessionId, payload);
  },
  deleteDynamicSession: async (sessionId: string) => {
    if (isStaticDemoMode()) return { deleted: false, session_id: sessionId };
    return liveWorkplaceApi.deleteDynamicSession(sessionId);
  },
};

export function buildExperimentWebSocketUrl(experimentId: string): string {
  return wsUrl(`/ws/experiments/${encodeURIComponent(experimentId)}`);
}
