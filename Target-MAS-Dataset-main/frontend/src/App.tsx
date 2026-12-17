import React, { useEffect, useState } from 'react';
import { KeyRound } from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Header } from './components/Header';
import { AdminTracesPage } from './pages/AdminTracesPage';
import { EnterprisePage } from './pages/EnterprisePage';
import { OfficePage } from './pages/OfficePage';
import { ResultsPage } from './pages/ResultsPage';
import { getStoredApiKey, setStoredApiKey } from './services/apiConfig';
import { isStaticDemoMode } from './services/staticMode';
import { useWorkplaceStore } from './store/workplaceStore';

const isAdminTracesView = (): boolean =>
  typeof window !== 'undefined' &&
  (new URLSearchParams(window.location.search).get('admin') === 'traces' || window.location.hash === '#admin');

const MainApp: React.FC = () => {
  const {
    workflows,
    selectedWorkflowId,
    activeTab,
    loading,
    error,
    authRequired,
    initialize,
    reconnectWithApiKey,
    selectWorkflow,
    deleteSession,
    setActiveTab,
    clearError,
    disconnectSocket,
  } = useWorkplaceStore();
  const [apiKeyInput, setApiKeyInput] = useState<string>(() => getStoredApiKey());

  useEffect(() => {
    void initialize();
    return () => {
      disconnectSocket();
    };
  }, [initialize, disconnectSocket]);

  return (
    <div style={{ minHeight: '100vh', display: 'flex', flexDirection: 'column', gap: 14, padding: 14 }}>
      <Header
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        workflows={workflows}
        selectedWorkflowId={selectedWorkflowId}
        onSelectWorkflow={(wfId) => void selectWorkflow(wfId)}
        onDeleteWorkflow={(wfId) => void deleteSession(wfId)}
      />

      {authRequired && !isStaticDemoMode() && (
        <div
          className="pixel-panel mono"
          style={{
            padding: '8px 12px',
            background: 'var(--badge-warn-bg)',
            display: 'flex',
            alignItems: 'center',
            gap: 8,
            flexWrap: 'wrap',
            fontSize: 11,
          }}
        >
          <KeyRound size={14} color="#8c4a0f" />
          <strong>API Key Required:</strong>
          <input
            type="password"
            className="pixel-input mono"
            style={{ width: 240, fontSize: 11 }}
            placeholder="Enter your API key"
            value={apiKeyInput}
            onChange={(e) => setApiKeyInput(e.target.value)}
          />
          <button
            type="button"
            className="pixel-btn"
            style={{ padding: '4px 10px', fontSize: 11 }}
            onClick={() => {
              setStoredApiKey(apiKeyInput);
              void reconnectWithApiKey();
            }}
          >
            Connect
          </button>
        </div>
      )}

      {error && (
        <div
          className="pixel-panel"
          style={{
            padding: '10px 14px',
            background: 'var(--badge-fail-bg)',
            color: 'var(--badge-fail-fg)',
            display: 'flex',
            justifyContent: 'space-between',
            alignItems: 'center',
          }}
        >
          <span className="mono" style={{ fontSize: 12 }}>
            {error}
          </span>
          <button type="button" onClick={clearError} className="pixel-btn" style={{ padding: '4px 8px' }}>
            Dismiss
          </button>
        </div>
      )}

      {loading && (
        <div className="pixel-panel mono" style={{ padding: 12, fontSize: 12 }}>
          Loading sessions...
        </div>
      )}

      <main style={{ flex: 1 }}>
        <ErrorBoundary>
          {activeTab === 'enterprise' && <EnterprisePage />}
          {activeTab === 'office' && <OfficePage />}
          {activeTab === 'results' && <ResultsPage />}
        </ErrorBoundary>
      </main>
    </div>
  );
};

export const App: React.FC = () => {
  if (isAdminTracesView()) {
    return <AdminTracesPage />;
  }
  return <MainApp />;
};

export default App;
