import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Sidebar } from './components/Sidebar';
import { CommandPalette } from './components/CommandPalette';
import { ToastItem, ToastStack } from './components/ToastStack';
import { RecipeGallery } from './components/RecipeGallery';
import { ModelHubAndCache } from './components/ModelHubAndCache';
import { HomePage } from './pages/HomePage';
import { NewOptimizationPage } from './pages/NewOptimizationPage';
import { RunningPage } from './pages/RunningPage';
import { ResultsPage } from './pages/ResultsPage';
import { LibraryPage } from './pages/LibraryPage';
import { SettingsPage } from './pages/SettingsPage';
import {
  ActiveOptimization,
  PruningRecipe,
  RunSummaryItem,
  StartOptimizationRequest,
  SystemInfo,
} from './types';
import { fetchActiveOptimization, fetchRecipes, fetchRuns, fetchSystemInfo } from './services/api';
import { ErrorBoundary } from './components/ErrorBoundary';
import { buildRoutePath, parseRoute } from './utils/router';
import {
  ThemeMode,
  applyTheme,
  loadStoredTheme,
  notifyBrowserJobOutcome,
  saveStoredTheme,
} from './utils/theme';
import { AlertCircle, Sparkles } from 'lucide-react';

const ACTIVE_POLL_MS = 4000;
const IDLE_POLL_MS = 15000;
const SYSTEM_REFRESH_MS = 60000;

export const App: React.FC = () => {
  const initialRoute =
    typeof window !== 'undefined' ? parseRoute(window.location.pathname) : { tab: 'home' as const };
  const [currentTab, setCurrentTab] = useState<string>(initialRoute.tab);
  const [activeRunId, setActiveRunId] = useState<string | undefined>(
    initialRoute.tab === 'running' ? initialRoute.runId : undefined
  );
  const [selectedResultRunId, setSelectedResultRunId] = useState<string | undefined>(
    initialRoute.tab === 'results' ? initialRoute.runId : undefined
  );
  const [clonedConfig, setClonedConfig] = useState<Partial<StartOptimizationRequest> | null>(null);
  const [sidebarCollapsed, setSidebarCollapsed] = useState<boolean>(() => {
    try {
      return typeof window !== 'undefined' && window.localStorage.getItem('pq_sidebar_collapsed') === '1';
    } catch {
      return false;
    }
  });
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [themeMode, setThemeMode] = useState<ThemeMode>(() => loadStoredTheme());
  const [toasts, setToasts] = useState<ToastItem[]>([]);
  const prevActiveJobRef = useRef<ActiveOptimization>({ active: false, job: null });

  const pushToast = useCallback((toast: Omit<ToastItem, 'id'>) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-4), { ...toast, id }]);
    setTimeout(() => {
      setToasts((prev) => prev.filter((item) => item.id !== id));
    }, 5000);
  }, []);

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((item) => item.id !== id));
  }, []);

  const handleSetTheme = useCallback((next: ThemeMode) => {
    setThemeMode(next);
    saveStoredTheme(next);
    applyTheme(next);
  }, []);

  const handleCycleTheme = useCallback(() => {
    const order: ThemeMode[] = ['light', 'dark', 'system'];
    handleSetTheme(order[(order.indexOf(themeMode) + 1) % order.length]);
  }, [themeMode, handleSetTheme]);

  useEffect(() => {
    applyTheme(themeMode);
    if (themeMode !== 'system' || typeof window === 'undefined' || !window.matchMedia) return;
    const mql = window.matchMedia('(prefers-color-scheme: dark)');
    const onChange = () => applyTheme('system');
    mql.addEventListener?.('change', onChange);
    return () => mql.removeEventListener?.('change', onChange);
  }, [themeMode]);

  const [systemInfo, setSystemInfo] = useState<SystemInfo | undefined>(undefined);
  const [recentRuns, setRecentRuns] = useState<RunSummaryItem[]>([]);
  const [recipes, setRecipes] = useState<PruningRecipe[]>([]);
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
          const prev = prevActiveJobRef.current;
          if (prev.active && prev.job && !active.active) {
            const title = `Optimization ${prev.job.run_id} finished`;
            const body = 'View results, Pareto frontier, and export options.';
            pushToast({ title, message: body, variant: 'success' });
            notifyBrowserJobOutcome(title, body);
          }
          prevActiveJobRef.current = active;
          setActiveJob(active);
          if (active.active && active.job) {
            setActiveRunId((p) => p ?? active.job!.run_id);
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
    fetchRecipes().then(setRecipes).catch(() => {});
  }, [loadAppState]);

  // Sync browser Back/Forward history navigation
  useEffect(() => {
    const onPopState = () => {
      const route = parseRoute(window.location.pathname);
      setCurrentTab(route.tab);
      if (route.tab === 'running' && route.runId) setActiveRunId(route.runId);
      if (route.tab === 'results' && route.runId) setSelectedResultRunId(route.runId);
    };
    window.addEventListener('popstate', onPopState);
    return () => window.removeEventListener('popstate', onPopState);
  }, []);

  // Global Cmd+K / Ctrl+K Command Palette shortcut
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'k') {
        event.preventDefault();
        setPaletteOpen((open) => !open);
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, []);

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

  const handleNavigate = useCallback((tab: string, runId?: string) => {
    let targetRunId = runId;
    if (tab === 'running') {
      if (runId) setActiveRunId(runId);
      else targetRunId = activeRunId || recentRuns[0]?.run_id;
    } else if (tab === 'results') {
      if (runId) setSelectedResultRunId(runId);
      else targetRunId = selectedResultRunId || recentRuns[0]?.run_id;
    }
    setCurrentTab(tab);
    if (typeof window !== 'undefined' && window.history?.pushState) {
      const nextPath = buildRoutePath(tab, targetRunId);
      if (window.location.pathname !== nextPath) {
        window.history.pushState({}, '', nextPath);
      }
    }
  }, [activeRunId, selectedResultRunId, recentRuns]);

  const handleToggleCollapse = () => {
    setSidebarCollapsed((prev) => {
      const next = !prev;
      try {
        window.localStorage.setItem('pq_sidebar_collapsed', next ? '1' : '0');
      } catch {
        // ignore storage restrictions
      }
      return next;
    });
  };

  const handleStartJob = (runId: string) => {
    setClonedConfig(null);
    setActiveRunId(runId);
    handleNavigate('running', runId);
    loadAppState(false);
  };

  const handleCloneConfig = useCallback((cfg: Partial<StartOptimizationRequest>) => {
    setClonedConfig(cfg);
    handleNavigate('new');
  }, [handleNavigate]);

  const handleSelectRecipe = useCallback((recipe: PruningRecipe) => {
    handleCloneConfig({
      model_id: recipe.model_id,
      benchmark: recipe.benchmark,
      retain: recipe.retain,
      preset: recipe.preset,
      strategy: recipe.strategy,
      device: recipe.recommended_device,
    });
  }, [handleCloneConfig]);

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
    <div className="min-h-screen bg-surface-50 text-stone-800 flex flex-col lg:flex-row font-sans selection:bg-sage-200">
      <Sidebar
        currentTab={currentTab}
        onNavigate={handleNavigate}
        onOpenCommandPalette={() => setPaletteOpen(true)}
        hasActiveJob={activeJob.active}
        activeRunId={activeJob.active && activeJob.job ? activeJob.job.run_id : activeRunId}
        latestRunId={resultsRunId}
        systemInfo={systemInfo}
        collapsed={sidebarCollapsed}
        onToggleCollapse={handleToggleCollapse}
        themeMode={themeMode}
        onCycleTheme={handleCycleTheme}
      />

      <div className="flex-1 flex flex-col min-w-0">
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
                recipes={recipes}
                onNavigate={handleNavigate}
                onSelectRecipe={handleSelectRecipe}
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

            {currentTab === 'recipes' && (
              <div className="max-w-5xl mx-auto space-y-6">
                <div>
                  <h1 className="text-2xl sm:text-3xl font-extrabold text-stone-900 tracking-tight">
                    Recipe Gallery
                  </h1>
                  <p className="text-sm text-stone-500 mt-1">
                    Pick a curated pruning configuration to pre-fill New Optimization.
                  </p>
                </div>
                <RecipeGallery recipes={recipes} selectedRecipeId={null} onSelect={handleSelectRecipe} />
              </div>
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

            {currentTab === 'models' && (
              <div className="max-w-5xl mx-auto space-y-6">
                <div>
                  <h1 className="text-2xl sm:text-3xl font-extrabold text-stone-900 tracking-tight">
                    Models &amp; Local Cache
                  </h1>
                  <p className="text-sm text-stone-500 mt-1">
                    Search Hugging Face Hub and manage cached model weights or intermediate checkpoints.
                  </p>
                </div>
                <ModelHubAndCache
                  defaultOpen
                  onSelectModel={(modelId) => handleCloneConfig({ model_id: modelId })}
                />
              </div>
            )}

            {currentTab === 'settings' && (
              <SettingsPage
                systemInfo={systemInfo}
                themeMode={themeMode}
                onChangeTheme={handleSetTheme}
              />
            )}
          </ErrorBoundary>
        </main>

        <footer className="border-t border-surface-border bg-surface-50/50 py-6 text-center text-xs text-stone-400">
          <p>PruneQuest Studio — Local-First Autonomous LLM Compression</p>
        </footer>
      </div>

      <CommandPalette
        open={paletteOpen}
        onClose={() => setPaletteOpen(false)}
        runs={recentRuns}
        recipes={recipes}
        onNavigate={handleNavigate}
        onSelectRecipe={handleSelectRecipe}
      />
      <ToastStack toasts={toasts} onDismiss={dismissToast} />
    </div>
  );
};

export default App;
