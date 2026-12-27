import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Navbar } from './components/Navbar';
import { HomePage } from './pages/HomePage';
import { NewOptimizationPage } from './pages/NewOptimizationPage';
import { RunningPage } from './pages/RunningPage';
import { ResultsPage } from './pages/ResultsPage';
import { LibraryPage } from './pages/LibraryPage';
import { ActiveOptimization, SystemInfo, RunSummaryItem, StartOptimizationRequest } from './types';
import { fetchSystemInfo, fetchRuns, fetchActiveOptimization } from './services/api';
import { ErrorBoundary } from './components/ErrorBoundary';
import { AlertCircle, Sparkles } from 'lucide-react';

const ACTIVE_POLL_MS = 4000;
const IDLE_POLL_MS = 15000;
const SYSTEM_REFRESH_MS = 60000;

export const App: React.FC = () => {
  const [currentTab, setCurrentTab] = useState<string>('home');
  const [activeRunId, setActiveRunId] = useState<string | undefined>(undefined);
  const [selectedResultRunId, setSelectedResultRunId] = useState<string | undefined>(undefined);
  const [clonedConfig, setClonedConfig] = useState<Partial<StartOptimizationRequest> | null>(null);

  const [systemInfo, setSystemInfo] = useState<SystemInfo | undefined>(undefined);
  const [recentRuns, setRecentRuns] = useState<RunSummaryItem[]>([]);
  const [activeJob, setActiveJob] = useState<ActiveOptimization>({
    active: false,
    job: null,
  });
  const [apiError, setApiError] = useState<string | null>(null);
  const lastSystemFetchRef = useRef<number>(0);

  const loadAppState = useCallback(async (forceSystem = false) => {
    const now = Date.now();
    const shouldFetchSystem = forceSystem || now - lastSystemFetchRef.current >= SYSTEM_REFRESH_MS;
    const errors: string[] = [];

    const tasks: Array<Promise<void>> = [
      fetchRuns(undefined, undefined)
        .then((runs) => setRecentRuns(runs))
        .catch((err) => {
          errors.push(err instanceof Error ? err.message : 'runs unavailable');
        }),
      fetchActiveOptimization()
        .then((active) => {
          setActiveJob(active);
          if (active.active && active.job) {
            setActiveRunId((prev) => prev ?? active.job!.run_id);
          }
        })
        .catch((err) => {
          errors.push(err instanceof Error ? err.message : 'active job status unavailable');
        }),
    ];

    if (shouldFetchSystem) {
      lastSystemFetchRef.current = now;
      tasks.push(
        fetchSystemInfo()
          .then((sys) => setSystemInfo(sys))
          .catch((err) => {
            lastSystemFetchRef.current = 0;
            errors.push(err instanceof Error ? err.message : 'system info unavailable');
          })
      );
    }

    await Promise.all(tasks);
    setApiError(errors.length > 0 ? `Studio API issue: ${errors.join(' · ')}` : null);
  }, []);

  useEffect(() => {
    loadAppState(true);
  }, [loadAppState]);

  useEffect(() => {
    const pollMs = activeJob.active ? ACTIVE_POLL_MS : IDLE_POLL_MS;
    let timer: ReturnType<typeof setInterval> | null = null;

    const start = () => {
      if (timer) clearInterval(timer);
      if (typeof document !== 'undefined' && document.hidden) return;
      timer = setInterval(() => {
        if (typeof document !== 'undefined' && document.hidden) return;
        loadAppState(false);
      }, pollMs);
    };

    const handleVisibility = () => {
      if (document.hidden) {
        if (timer) {
          clearInterval(timer);
          timer = null;
        }
      } else {
        loadAppState(true);
        start();
      }
    };

    start();
    document.addEventListener('visibilitychange', handleVisibility);
    return () => {
      if (timer) clearInterval(timer);
      document.removeEventListener('visibilitychange', handleVisibility);
    };
  }, [activeJob.active, loadAppState]);

  const handleNavigate = (tab: string, runId?: string) => {
    if (tab === 'running') {
      if (runId) setActiveRunId(runId);
      setCurrentTab('running');
    } else if (tab === 'results') {
      if (runId) setSelectedResultRunId(runId);
      setCurrentTab('results');
    } else {
      setCurrentTab(tab);
    }
  };

  const handleStartJob = (runId: string) => {
    setClonedConfig(null);
    setActiveRunId(runId);
    setCurrentTab('running');
    loadAppState(false);
  };

  const handleCloneConfig = (cfg: Partial<StartOptimizationRequest>) => {
    setClonedConfig(cfg);
    setCurrentTab('new');
  };

  const runningRunId = activeRunId || recentRuns[0]?.run_id;
  const resultsRunId = selectedResultRunId || recentRuns[0]?.run_id;

  const renderEmptyRunState = (heading: string, description: string) => (
    <div className="max-w-lg mx-auto my-12 bg-white border border-surface-border rounded-2xl p-8 text-center shadow-sm space-y-3">
      <Sparkles className="w-8 h-8 text-sage-700 mx-auto" />
      <h2 className="text-lg font-bold text-stone-900">{heading}</h2>
      <p className="text-xs text-stone-600">{description}</p>
      <button
        type="button"
        onClick={() => handleNavigate('new')}
        className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-4 py-2 rounded-xl"
      >
        Start New Optimization
      </button>
    </div>
  );

  return (
    <div className="min-h-screen bg-surface-50 text-stone-800 flex flex-col font-sans selection:bg-sage-200">
      <Navbar
        currentTab={currentTab}
        onSelectTab={handleNavigate}
        hasActiveJob={activeJob.active}
        activeRunId={activeJob.active && activeJob.job ? activeJob.job.run_id : activeRunId}
        systemInfo={systemInfo}
      />

      {apiError && (
        <div role="alert" className="bg-amber-50 border-b border-amber-200 px-4 py-2 text-xs text-amber-950">
          <div className="max-w-7xl mx-auto flex items-center justify-between gap-3">
            <span className="inline-flex items-center gap-1.5">
              <AlertCircle className="w-3.5 h-3.5 text-amber-700 flex-shrink-0" />
              <span>{apiError}</span>
            </span>
            <button
              type="button"
              onClick={() => loadAppState(true)}
              className="font-semibold underline hover:text-amber-800 flex-shrink-0"
            >
              Retry
            </button>
          </div>
        </div>
      )}

      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-8 sm:py-10">
        <ErrorBoundary>
          {currentTab === 'home' && (
            <HomePage
              systemInfo={systemInfo}
              recentRuns={recentRuns}
              activeJob={activeJob}
              onNavigate={handleNavigate}
            />
          )}

          {currentTab === 'new' && (
            <NewOptimizationPage
              key={clonedConfig ? JSON.stringify(clonedConfig) : 'default-new'}
              onStartJob={handleStartJob}
              systemInfo={systemInfo}
              initialConfig={clonedConfig}
            />
          )}

          {currentTab === 'running' &&
            (runningRunId ? (
              <RunningPage
                key={runningRunId}
                runId={runningRunId}
                onNavigate={handleNavigate}
              />
            ) : (
              renderEmptyRunState(
                'No active optimization yet',
                'Start a pruning run to stream live candidate evaluations and metrics here.'
              )
            ))}

          {currentTab === 'results' &&
            (resultsRunId ? (
              <ResultsPage
                key={resultsRunId}
                runId={resultsRunId}
                onNavigate={handleNavigate}
                onCloneConfig={handleCloneConfig}
              />
            ) : (
              renderEmptyRunState(
                'No completed runs to inspect',
                'Run your first optimization to inspect checkpoints, export GGUF, and test prompts.'
              )
            ))}

          {currentTab === 'library' && (
            <LibraryPage onNavigate={handleNavigate} onCloneConfig={handleCloneConfig} />
          )}
        </ErrorBoundary>
      </main>

      <footer className="border-t border-surface-border bg-surface-50/50 py-6 text-center text-xs text-stone-400">
        <p>PruneQuest Studio — Local-First Autonomous LLM Compression</p>
      </footer>
    </div>
  );
};

export default App;
