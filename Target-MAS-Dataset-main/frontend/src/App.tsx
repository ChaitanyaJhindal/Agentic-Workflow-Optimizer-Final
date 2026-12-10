import React, { useEffect, useState } from 'react';
import { KeyRound } from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { Header } from './components/Header';
import { ExperimentsPage } from './pages/ExperimentsPage';
import { OfficePage } from './pages/OfficePage';
import { PerformanceReviewPage } from './pages/PerformanceReviewPage';
import { QualityLabPage } from './pages/QualityLabPage';
import { ReportsPage } from './pages/ReportsPage';
import { EnterprisePage } from './pages/EnterprisePage';
import { getStoredApiKey, setStoredApiKey } from './services/apiConfig';
import { isStaticDemoMode } from './services/staticMode';
import { useWorkplaceStore } from './store/workplaceStore';

export const App: React.FC = () => {
  const {
    workflows,
    selectedWorkflowId,
    activeTab,
    soundMuted,
    loading,
    error,
    authRequired,
    initialize,
    reconnectWithApiKey,
    selectWorkflow,
    deleteSession,
    openConnectOption,
    setActiveTab,
    toggleSoundMuted,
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
        onConnectClick={() => openConnectOption('drop')}
        soundMuted={soundMuted}
        onToggleSound={toggleSoundMuted}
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
          <strong>AWO_API_KEY Required (Hosted Security):</strong>
          <input
            type="password"
            className="pixel-input mono"
            style={{ width: 240, fontSize: 11 }}
            placeholder="Paste AWO_API_KEY to unlock live Office"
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
            Unlock &amp; Reconnect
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
          Loading dynamic Agentic Workplace sessions...
        </div>
      )}

      <main style={{ flex: 1 }}>
        <ErrorBoundary>
          {activeTab === 'office' && <OfficePage />}
          {activeTab === 'experiments' && <ExperimentsPage />}
          {activeTab === 'quality_lab' && <QualityLabPage />}
          {activeTab === 'performance_review' && <PerformanceReviewPage />}
          {activeTab === 'reports' && <ReportsPage />}
          {activeTab === 'enterprise' && <EnterprisePage />}
        </ErrorBoundary>
      </main>
    </div>
  );
};

export default App;
