import React, { Suspense, useState, useEffect, useRef } from 'react';
import {
  CheckCircle2,
  Copy,
  Download,
  ArrowRight,
  RotateCcw,
  AlertCircle,
  Trash2,
  Star,
} from 'lucide-react';
import { RunDetailItem, RunArtifactsResponse, FrontierCheckpoint, StartOptimizationRequest } from '../types';
import {
  fetchRunDetails,
  fetchRunReport,
  fetchRunArtifacts,
  fetchRunFrontier,
  fetchRunCloneConfig,
  exportFrontierCheckpoint,
  getArtifactDownloadUrl,
  getCheckpointArchiveUrl,
  resumeRun,
  deleteRun,
  updateRunMetadata,
} from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import { MetricCard } from '../components/MetricCard';
import { ExportAndTestPanel } from '../components/ExportAndTestPanel';
import { ZeroBaselineBanner } from '../components/ZeroBaselineBanner';

const ReportMarkdown = React.lazy(() => import('../components/ReportMarkdown'));

interface ResultsPageProps {
  runId: string;
  onNavigate: (tab: string, runId?: string) => void;
  onCloneConfig?: (config: Partial<StartOptimizationRequest>) => void;
}

export const ResultsPage: React.FC<ResultsPageProps> = ({ runId, onNavigate, onCloneConfig }) => {
  const [details, setDetails] = useState<RunDetailItem | null>(null);
  const [loading, setLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [copiedSnippet, setCopiedSnippet] = useState<boolean>(false);
  const [copiedPath, setCopiedPath] = useState<boolean>(false);
  const [reportMarkdown, setReportMarkdown] = useState<string | null>(null);
  const [artifacts, setArtifacts] = useState<RunArtifactsResponse | null>(null);
  const [frontier, setFrontier] = useState<FrontierCheckpoint[]>([]);
  const [exportStatus, setExportStatus] = useState<string | null>(null);
  const [exportingId, setExportingId] = useState<string | null>(null);
  const [activeArtifactTab, setActiveArtifactTab] = useState<'config' | 'history' | 'pareto'>('config');
  const [resultTab, setResultTab] = useState<'summary' | 'pareto' | 'export' | 'prompt' | 'artifacts' | 'report'>('summary');
  const [confirmDelete, setConfirmDelete] = useState<boolean>(false);
  const [deleting, setDeleting] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const [secondaryError, setSecondaryError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState<number>(0);
  const [labelDraft, setLabelDraft] = useState<string>('');
  const [notesDraft, setNotesDraft] = useState<string>('');
  const [tagsDraft, setTagsDraft] = useState<string>('');
  const [pinnedDraft, setPinnedDraft] = useState<boolean>(false);
  const [savingMeta, setSavingMeta] = useState<boolean>(false);
  const [metaSavedMsg, setMetaSavedMsg] = useState<string | null>(null);
  const pageSignal = useRef<AbortSignal | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const { signal } = controller;
    pageSignal.current = signal;
    setSecondaryError(null);
    const warnings: string[] = [];
    const noteWarning = (label: string, err: unknown) => {
      const msg = err instanceof Error ? err.message : String(err);
      if (!/not found/i.test(msg)) {
        warnings.push(`${label}: ${msg}`);
        setSecondaryError(`Some run details could not load (${warnings.join(' · ')}).`);
      }
    };

    fetchRunDetails(runId, signal)
      .then((data) => {
        if (!signal.aborted) {
          setDetails(data);
          setLabelDraft(data.display_name || '');
          setNotesDraft(data.notes || '');
          setTagsDraft((data.tags || []).join(', '));
          setPinnedDraft(Boolean(data.pinned));
        }
      })
      .catch((err) => {
        if (!signal.aborted) setError(err.message);
      })
      .finally(() => {
        if (!signal.aborted) setLoading(false);
      });

    fetchRunReport(runId, signal)
      .then((data) => {
        if (!signal.aborted) setReportMarkdown(data.summary_markdown);
      })
      .catch((err) => {
        if (!signal.aborted) noteWarning('report', err);
      });

    fetchRunArtifacts(runId, signal)
      .then((data) => {
        if (!signal.aborted) {
          setArtifacts(data);
          if (data.resolved_config_yaml) {
            setActiveArtifactTab('config');
          } else if (data.history_csv) {
            setActiveArtifactTab('history');
          } else if (data.pareto_frontier_json) {
            setActiveArtifactTab('pareto');
          }
        }
      })
      .catch((err) => {
        if (!signal.aborted) noteWarning('artifacts', err);
      });

    fetchRunFrontier(runId, signal)
      .then((data) => {
        if (!signal.aborted) setFrontier(data.frontier || []);
      })
      .catch((err) => {
        if (!signal.aborted) noteWarning('frontier', err);
      });

    return () => controller.abort();
  }, [runId, reloadTick]);

  const bestCheckpointPath = details?.best_checkpoint;

  const pythonSnippet = bestCheckpointPath ? `from transformers import AutoModelForCausalLM, AutoTokenizer

checkpoint_path = ${JSON.stringify(bestCheckpointPath)}
tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
model = AutoModelForCausalLM.from_pretrained(
    checkpoint_path,
    device_map="auto",
    torch_dtype="auto"
)
` : '';

  const handleCopySnippet = () => {
    if (!navigator.clipboard?.writeText) {
      setActionError('Clipboard access is unavailable in this browser context.');
      return;
    }
    navigator.clipboard
      .writeText(pythonSnippet)
      .then(() => {
        setCopiedSnippet(true);
        setTimeout(() => setCopiedSnippet(false), 2000);
      })
      .catch((e: any) => {
        setActionError(`Could not copy snippet: ${e?.message || 'clipboard permission denied'}`);
      });
  };

  const handleCopyPath = () => {
    if (!bestCheckpointPath) return;
    if (!navigator.clipboard?.writeText) {
      setActionError('Clipboard access is unavailable in this browser context.');
      return;
    }
    navigator.clipboard
      .writeText(bestCheckpointPath)
      .then(() => {
        setCopiedPath(true);
        setTimeout(() => setCopiedPath(false), 2000);
      })
      .catch((e: any) => {
        setActionError(`Could not copy path: ${e?.message || 'clipboard permission denied'}`);
      });
  };

  const handleDownloadReport = () => {
    if (!reportMarkdown) return;
    const blob = new Blob([reportMarkdown], { type: 'text/markdown' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `prunequest_summary_${runId}.md`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleResume = async () => {
    const signal = pageSignal.current;
    setActionError(null);
    try {
      const res = await resumeRun(runId);
      if (!signal?.aborted) onNavigate('running', res.run_id);
    } catch (e: any) {
      if (!signal?.aborted) setActionError(`Could not resume: ${e.message}`);
    }
  };

  const handleDelete = async () => {
    setDeleting(true);
    setActionError(null);
    try {
      await deleteRun(runId);
      onNavigate('library');
    } catch (e: any) {
      setActionError(`Could not delete run: ${e.message}`);
      setConfirmDelete(false);
    } finally {
      setDeleting(false);
    }
  };

  const handleSaveMetadata = async () => {
    setSavingMeta(true);
    setMetaSavedMsg(null);
    setActionError(null);
    try {
      const parsedTags = tagsDraft
        .split(',')
        .map((t) => t.trim())
        .filter(Boolean);
      const saved = await updateRunMetadata(runId, {
        display_name: labelDraft.trim() || null,
        notes: notesDraft.trim(),
        tags: parsedTags,
        pinned: pinnedDraft,
      });
      setDetails((prev) => (prev ? { ...prev, ...saved } : prev));
      setMetaSavedMsg('Saved');
      setTimeout(() => setMetaSavedMsg(null), 1800);
    } catch (e: any) {
      setActionError(`Could not save metadata: ${e.message}`);
    } finally {
      setSavingMeta(false);
    }
  };

  const handleClone = async () => {
    if (!onCloneConfig) return;
    setActionError(null);
    try {
      const res = await fetchRunCloneConfig(runId);
      onCloneConfig(res.config);
    } catch (e: any) {
      setActionError(`Could not clone config: ${e.message}`);
    }
  };

  const handleExportFrontier = async (iterationId: string) => {
    setExportingId(iterationId);
    setExportStatus(null);
    setActionError(null);
    try {
      const res = await exportFrontierCheckpoint(runId, iterationId);
      setExportStatus(`Exported ${iterationId} to ${res.output_dir}`);
    } catch (e: any) {
      setActionError(`Frontier export failed: ${e.message}`);
    } finally {
      setExportingId(null);
    }
  };

  if (loading) {
    return (
      <div className="text-center py-24">
        <span className="w-6 h-6 border-2 border-sage-600 border-t-transparent rounded-full animate-spin inline-block" />
        <p className="text-xs text-stone-500 mt-2">Loading optimization results...</p>
      </div>
    );
  }

  if (error || !details) {
    return (
      <div className="bg-rose-50 border border-rose-200 rounded-2xl p-8 text-center max-w-lg mx-auto">
        <AlertCircle className="w-8 h-8 text-rose-500 mx-auto mb-2" />
        <h2 className="text-base font-bold text-rose-900">Run Not Found</h2>
        <p className="text-xs text-rose-700 mt-1">{error || 'Could not find details for this run.'}</p>
        <button
          onClick={() => onNavigate('library')}
          className="mt-4 bg-white border border-rose-200 text-rose-800 text-xs font-semibold px-4 py-2 rounded-xl"
        >
          Return to Library
        </button>
      </div>
    );
  }

  const zeroBaseline = details.original_parameters > 0 && details.baseline_accuracy <= 0;
  const origGbEst = (details.original_parameters * 2) / 1e9;
  const finalGbEst = (details.final_parameters * 2) / 1e9;
  const accDeltaPp = (details.final_accuracy - details.baseline_accuracy) * 100;

  return (
    <div className="max-w-5xl mx-auto space-y-8">
      {actionError && (
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center justify-between">
          <span>{actionError}</span>
          <button onClick={() => setActionError(null)} className="font-semibold underline ml-4">Dismiss</button>
        </div>
      )}
      {secondaryError && (
        <div role="alert" className="bg-amber-50 border border-amber-200 rounded-xl p-3 text-xs text-amber-950 flex items-center justify-between gap-3">
          <span>{secondaryError}</span>
          <button onClick={() => setReloadTick((n) => n + 1)} className="font-semibold underline flex-shrink-0">
            Retry
          </button>
        </div>
      )}
      {/* Hero Completion Card */}
      <div className="bg-white border border-surface-border rounded-2xl p-8 shadow-sm space-y-6">
        <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-2">
              <StatusBadge status={details.status} />
              {details.reload_verified && (
                <span className="inline-flex items-center gap-1 bg-emerald-50 text-emerald-800 border border-emerald-200 px-2.5 py-0.5 rounded-full text-xs font-semibold">
                  <CheckCircle2 className="w-3.5 h-3.5 text-emerald-600" />
                  Reload Verified
                </span>
              )}
            </div>
            <h1 className="text-2xl sm:text-3xl font-extrabold text-stone-900 tracking-tight">
              {details.display_name || details.model_id}
            </h1>
            {details.display_name && (
              <p className="text-xs font-mono text-stone-500 mt-0.5">{details.model_id}</p>
            )}
            <p className="text-xs text-stone-500 mt-1">
              Pruned with <span className="font-semibold capitalize">{details.strategy}</span> on{' '}
              <span className="font-semibold">{details.benchmark}</span> benchmark
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            {!confirmDelete ? (
              <button
                onClick={() => setConfirmDelete(true)}
                className="inline-flex items-center gap-1.5 bg-rose-50 hover:bg-rose-100 text-rose-800 border border-rose-200 text-xs font-semibold px-3 py-2 rounded-xl transition-colors"
              >
                <Trash2 className="w-3.5 h-3.5" />
                <span>Delete Run</span>
              </button>
            ) : (
              <div className="inline-flex items-center gap-2 bg-rose-50 border border-rose-200 rounded-xl px-3 py-1.5">
                <span className="text-xs font-medium text-rose-900">Delete run?</span>
                <button
                  onClick={handleDelete}
                  disabled={deleting}
                  className="bg-rose-700 hover:bg-rose-800 text-white text-xs font-semibold px-2.5 py-1 rounded-lg disabled:opacity-50"
                >
                  {deleting ? 'Deleting...' : 'Confirm'}
                </button>
                <button
                  onClick={() => setConfirmDelete(false)}
                  disabled={deleting}
                  className="bg-white text-stone-700 border border-stone-200 text-xs font-semibold px-2 py-1 rounded-lg"
                >
                  Cancel
                </button>
              </div>
            )}
            {details.resumable && (
              <button
                onClick={handleResume}
                className="inline-flex items-center gap-1.5 bg-amber-50 hover:bg-amber-100 text-amber-900 border border-amber-200 text-xs font-semibold px-3.5 py-2 rounded-xl transition-colors"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                <span>Resume Search</span>
              </button>
            )}
            {reportMarkdown && (
              <button
                onClick={handleDownloadReport}
                className="inline-flex items-center gap-1.5 bg-surface-100 hover:bg-surface-200 text-stone-700 border border-surface-border text-xs font-semibold px-3.5 py-2 rounded-xl transition-colors"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Summary Report</span>
              </button>
            )}
            {onCloneConfig && (
              <button
                type="button"
                onClick={handleClone}
                className="inline-flex items-center gap-1.5 bg-surface-100 hover:bg-surface-200 text-stone-700 border border-surface-border text-xs font-semibold px-3.5 py-2 rounded-xl transition-colors"
              >
                <Copy className="w-3.5 h-3.5" />
                <span>Clone Config</span>
              </button>
            )}
            <button
              onClick={() => onNavigate('new')}
              className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-4 py-2 rounded-xl shadow-sm transition-colors"
            >
              <span>Optimize Another</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          </div>
        </div>

        {/* 4 Primary KPI Metrics */}
        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 pt-2">
          <MetricCard
            variant="compact"
            label="Parameter Reduction"
            value={`-${details.compression_pct.toFixed(1)}%`}
            subtext={`${(details.original_parameters / 1e9).toFixed(2)}B → ${(details.final_parameters / 1e9).toFixed(2)}B`}
          />
          <MetricCard
            variant="compact"
            label="Accuracy Retention"
            value={zeroBaseline ? 'N/A' : `${details.accuracy_retention_pct.toFixed(1)}%`}
            subtext={
              zeroBaseline
                ? 'Baseline: 0.0% (undefined)'
                : `Target: ≥ ${details.retention_target_pct.toFixed(1)}%`
            }
          />
          <MetricCard
            variant="compact"
            label="Benchmark Accuracy"
            value={`${(details.final_accuracy * 100).toFixed(1)}%`}
            subtext={`Baseline: ${(details.baseline_accuracy * 100).toFixed(1)}%`}
          />
          <MetricCard
            variant="compact"
            label="Execution Time"
            value={
              details.elapsed_time_sec < 60
                ? `${details.elapsed_time_sec.toFixed(0)}s`
                : `${(details.elapsed_time_sec / 60).toFixed(1)}m`
            }
            subtext={`Device: ${details.device}`}
          />
        </div>
      </div>

      {zeroBaseline && <ZeroBaselineBanner benchmark={details.benchmark} />}

      {/* Tabbed Results Navigation (#243) */}
      <div className="flex flex-wrap items-center gap-1.5 bg-white border border-surface-border rounded-2xl p-2 shadow-sm">
        {(
          [
            ['summary', 'Summary'],
            ['pareto', `Pareto (${frontier.length})`],
            ['export', 'Export'],
            ['prompt', 'Prompt Test'],
            ['artifacts', 'Artifacts'],
            ['report', 'Report'],
          ] as const
        ).map(([id, label]) => (
          <button
            key={id}
            type="button"
            onClick={() => setResultTab(id)}
            className={`px-3.5 py-2 rounded-xl text-xs font-semibold transition-colors ${
              resultTab === id
                ? 'bg-sage-700 text-white shadow-sm'
                : 'text-stone-600 hover:bg-surface-100 hover:text-stone-900'
            }`}
          >
            {label}
          </button>
        ))}
      </div>

      {/* Before → After Weight & Quality Delta Strip */}
      {resultTab === 'summary' && (
        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
          <div className="bg-white border border-surface-border rounded-xl p-4 shadow-sm">
            <span className="text-[10px] uppercase font-bold text-stone-400">Est. FP16 Weight Size</span>
            <p className="font-mono font-bold text-stone-900 text-base mt-1">
              {origGbEst.toFixed(2)} GB → {finalGbEst.toFixed(2)} GB
            </p>
            <p className="text-[11px] text-stone-500 mt-0.5">
              Est. savings: {Math.max(0, origGbEst - finalGbEst).toFixed(2)} GB
            </p>
          </div>
          <div className="bg-white border border-surface-border rounded-xl p-4 shadow-sm">
            <span className="text-[10px] uppercase font-bold text-stone-400">Accuracy Delta</span>
            <p className={`font-mono font-bold text-base mt-1 ${accDeltaPp >= -1 ? 'text-emerald-700' : 'text-amber-700'}`}>
              {accDeltaPp >= 0 ? '+' : ''}{accDeltaPp.toFixed(2)} pp
            </p>
            <p className="text-[11px] text-stone-500 mt-0.5">
              {(details.baseline_accuracy * 100).toFixed(1)}% → {(details.final_accuracy * 100).toFixed(1)}% on {details.benchmark}
            </p>
          </div>
          <div className="bg-white border border-surface-border rounded-xl p-4 shadow-sm">
            <span className="text-[10px] uppercase font-bold text-stone-400">Parameters Removed</span>
            <p className="font-mono font-bold text-stone-900 text-base mt-1">
              {(details.parameters_pruned / 1e6).toFixed(1)}M
            </p>
            <p className="text-[11px] text-stone-500 mt-0.5">
              Strategy: <span className="uppercase font-semibold">{details.strategy}</span> · Preset: {details.preset}
            </p>
          </div>
        </div>
      )}

      {/* Run Notes, Label, Tags & Pin (#238) */}
      {resultTab === 'summary' && <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-3 text-xs">
        <div className="flex items-center justify-between">
          <h2 className="text-sm font-bold text-stone-900">Run Label, Notes &amp; Tags</h2>
          <button
            type="button"
            onClick={() => setPinnedDraft((v) => !v)}
            className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border font-semibold ${
              pinnedDraft
                ? 'bg-amber-50 border-amber-300 text-amber-800'
                : 'bg-surface-50 border-surface-border text-stone-600'
            }`}
          >
            <Star className={`w-3.5 h-3.5 ${pinnedDraft ? 'fill-current' : ''}`} />
            <span>{pinnedDraft ? 'Pinned' : 'Pin run'}</span>
          </button>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
          <label className="space-y-1">
            <span className="font-semibold text-stone-700">Display Name</span>
            <input
              type="text"
              value={labelDraft}
              onChange={(e) => setLabelDraft(e.target.value)}
              placeholder="e.g. Qwen 0.5B — 20% FLAP sweep"
              className="w-full rounded-lg border border-surface-border bg-surface-50 px-3 py-1.5"
            />
          </label>
          <label className="space-y-1">
            <span className="font-semibold text-stone-700">Tags (comma-separated)</span>
            <input
              type="text"
              value={tagsDraft}
              onChange={(e) => setTagsDraft(e.target.value)}
              placeholder="e.g. prod, fast, gsm8k"
              className="w-full rounded-lg border border-surface-border bg-surface-50 px-3 py-1.5"
            />
          </label>
        </div>
        <label className="block space-y-1">
          <span className="font-semibold text-stone-700">Notes</span>
          <textarea
            rows={2}
            value={notesDraft}
            onChange={(e) => setNotesDraft(e.target.value)}
            placeholder="Observations, downstream latency notes, follow-up ideas..."
            className="w-full rounded-lg border border-surface-border bg-surface-50 px-3 py-1.5"
          />
        </label>
        <div className="flex items-center gap-2">
          <button
            type="button"
            disabled={savingMeta}
            onClick={handleSaveMetadata}
            className="bg-sage-700 hover:bg-sage-800 text-white font-semibold px-3.5 py-1.5 rounded-lg disabled:opacity-50"
          >
            {savingMeta ? 'Saving…' : 'Save Metadata'}
          </button>
          {metaSavedMsg && <span className="text-emerald-700 font-semibold">{metaSavedMsg}</span>}
        </div>
      </div>}

      {/* Deployment & Checkpoint Card */}
      {resultTab === 'summary' && (bestCheckpointPath ? (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-sm font-bold text-stone-900">Verified Hugging Face Checkpoint</h2>
              <p className="text-xs text-stone-500">
                Directly loadable with AutoModelForCausalLM without custom code
              </p>
            </div>
            <div className="flex flex-wrap items-center gap-2">
              <a
                href={getCheckpointArchiveUrl(runId, 'tar.gz')}
                download
                className="inline-flex items-center gap-1 text-xs text-stone-700 bg-surface-100 hover:bg-surface-200 border border-surface-border px-2.5 py-1.5 rounded-lg font-semibold"
              >
                <Download className="w-3.5 h-3.5" />
                <span>.tar.gz</span>
              </a>
              <a
                href={getCheckpointArchiveUrl(runId, 'zip')}
                download
                className="inline-flex items-center gap-1 text-xs text-stone-700 bg-surface-100 hover:bg-surface-200 border border-surface-border px-2.5 py-1.5 rounded-lg font-semibold"
              >
                <Download className="w-3.5 h-3.5" />
                <span>.zip</span>
              </a>
              <button
                onClick={handleCopyPath}
                className="inline-flex items-center gap-1.5 text-xs text-sage-800 bg-sage-100 hover:bg-sage-200 px-3 py-1.5 rounded-lg font-medium transition-colors"
              >
                <Copy className="w-3.5 h-3.5" />
                <span>{copiedPath ? 'Path Copied!' : 'Copy Path'}</span>
              </button>
            </div>
          </div>

          <div className="bg-surface-100 border border-surface-border rounded-xl p-3 font-mono text-xs text-stone-800 break-all select-all">
            {bestCheckpointPath}
          </div>

          {/* Python Snippet */}
          <div className="space-y-2 pt-2">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-stone-700">Python Loading Snippet</span>
              <button
                onClick={handleCopySnippet}
                className="text-xs text-sage-700 hover:text-sage-900 font-semibold inline-flex items-center gap-1"
              >
                <Copy className="w-3 h-3" />
                <span>{copiedSnippet ? 'Copied to Clipboard!' : 'Copy Snippet'}</span>
              </button>
            </div>
            <pre className="bg-stone-900 text-stone-100 p-4 rounded-xl text-xs font-mono overflow-x-auto leading-relaxed">
              {pythonSnippet}
            </pre>
          </div>
        </div>
      ) : (
        <p className="text-sm text-stone-600">No best checkpoint is available for this run.</p>
      ))}

      {/* Quantized Export (GGUF / BnB / GPTQ / AWQ) & Prompt Smoke Test */}
      {(resultTab === 'export' || resultTab === 'prompt') && bestCheckpointPath && (
        <ExportAndTestPanel
          key={`export-panel-${resultTab}`}
          runId={runId}
          modelId={details.model_id}
          initialTab={resultTab}
        />
      )}
      {(resultTab === 'export' || resultTab === 'prompt') && !bestCheckpointPath && (
        <p className="text-sm text-stone-600 bg-white border border-surface-border rounded-2xl p-6">
          No best checkpoint is available for export or prompt testing on this run.
        </p>
      )}

      {/* Pareto Frontier Checkpoints (#81) */}
      {resultTab === 'pareto' && (frontier.length > 0 ? (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-3 overflow-x-auto">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-stone-900">Pareto Frontier Checkpoints</h2>
            {exportStatus && <span className="text-xs text-emerald-700 font-semibold">{exportStatus}</span>}
          </div>
          <table className="w-full text-left text-xs">
            <thead>
              <tr className="border-b border-surface-border text-stone-500">
                <th className="py-1.5 pr-3">Checkpoint</th>
                <th className="py-1.5 pr-3">Params</th>
                <th className="py-1.5 pr-3">Quality</th>
                <th className="py-1.5 pr-3">Retention</th>
                <th className="py-1.5 pr-3">Status</th>
                <th className="py-1.5">Action</th>
              </tr>
            </thead>
            <tbody>
              {frontier.map((pt) => (
                <tr key={pt.iteration_id} className="border-b border-surface-border/60">
                  <td className="py-2 pr-3 font-mono">{pt.iteration_id}</td>
                  <td className="py-2 pr-3 font-mono">{(pt.params / 1e6).toFixed(1)}M</td>
                  <td className="py-2 pr-3 font-mono">{(pt.accuracy * 100).toFixed(2)}%</td>
                  <td className="py-2 pr-3 font-mono">{pt.accuracy_retention_pct.toFixed(1)}%</td>
                  <td className="py-2 pr-3">{pt.artifact_available ? 'Available' : 'Missing'}</td>
                  <td className="py-2">
                    <button
                      disabled={!pt.artifact_available || exportingId === pt.iteration_id}
                      onClick={() => handleExportFrontier(pt.iteration_id)}
                      className="bg-sage-700 hover:bg-sage-800 text-white px-2.5 py-1 rounded-lg font-semibold disabled:opacity-40"
                    >
                      {exportingId === pt.iteration_id ? 'Exporting...' : 'Export'}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <p className="text-sm text-stone-600 bg-white border border-surface-border rounded-2xl p-6">
          No Pareto frontier checkpoints were recorded for this run.
        </p>
      ))}

      {/* Inspectable Run Artifacts */}
      {resultTab === 'artifacts' && (artifacts && (artifacts.resolved_config_yaml || artifacts.history_csv || artifacts.pareto_frontier_json) ? (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <h2 className="text-sm font-bold text-stone-900">Inspectable Run Artifacts</h2>
            <div className="flex items-center gap-2">
              {artifacts.resolved_config_yaml && (
                <button
                  onClick={() => setActiveArtifactTab('config')}
                  className={`text-xs font-semibold px-3 py-1.5 rounded-lg border ${
                    activeArtifactTab === 'config' ? 'bg-sage-700 text-white border-sage-700' : 'bg-white text-stone-700 border-surface-border'
                  }`}
                >
                  resolved_config.yaml
                </button>
              )}
              {artifacts.history_csv && (
                <button
                  onClick={() => setActiveArtifactTab('history')}
                  className={`text-xs font-semibold px-3 py-1.5 rounded-lg border ${
                    activeArtifactTab === 'history' ? 'bg-sage-700 text-white border-sage-700' : 'bg-white text-stone-700 border-surface-border'
                  }`}
                >
                  history.csv
                </button>
              )}
              {artifacts.pareto_frontier_json && (
                <button
                  onClick={() => setActiveArtifactTab('pareto')}
                  className={`text-xs font-semibold px-3 py-1.5 rounded-lg border ${
                    activeArtifactTab === 'pareto' ? 'bg-sage-700 text-white border-sage-700' : 'bg-white text-stone-700 border-surface-border'
                  }`}
                >
                  pareto_frontier.json
                </button>
              )}
            </div>
          </div>
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
            <span className="text-stone-500">Download raw artifact:</span>
            <div className="flex flex-wrap items-center gap-2">
              {artifacts.resolved_config_yaml && (
                <a href={getArtifactDownloadUrl(runId, 'resolved_config.yaml')} download className="text-sage-700 hover:underline font-semibold inline-flex items-center gap-1">
                  <Download className="w-3 h-3" />resolved_config.yaml
                </a>
              )}
              {artifacts.history_csv && (
                <a href={getArtifactDownloadUrl(runId, 'history.csv')} download className="text-sage-700 hover:underline font-semibold inline-flex items-center gap-1">
                  <Download className="w-3 h-3" />history.csv
                </a>
              )}
              {artifacts.pareto_frontier_json && (
                <a href={getArtifactDownloadUrl(runId, 'pareto_frontier.json')} download className="text-sage-700 hover:underline font-semibold inline-flex items-center gap-1">
                  <Download className="w-3 h-3" />pareto_frontier.json
                </a>
              )}
              {reportMarkdown && (
                <a href={getArtifactDownloadUrl(runId, 'summary.md')} download className="text-sage-700 hover:underline font-semibold inline-flex items-center gap-1">
                  <Download className="w-3 h-3" />summary.md
                </a>
              )}
            </div>
          </div>
          <pre className="bg-surface-50 border border-surface-border rounded-xl p-4 text-xs font-mono text-stone-800 max-h-80 overflow-auto">
            {activeArtifactTab === 'config'
              ? artifacts.resolved_config_yaml || 'Not available'
              : activeArtifactTab === 'history'
                ? artifacts.history_csv || 'Not available'
                : artifacts.pareto_frontier_json || 'Not available'}
          </pre>
        </div>
      ) : (
        <p className="text-sm text-stone-600 bg-white border border-surface-border rounded-2xl p-6">
          No inspectable run artifacts found on disk for this run.
        </p>
      ))}

      {/* Markdown Report Preview (if available) */}
      {resultTab === 'report' && (reportMarkdown ? (
        <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-stone-900">Summary Report</h2>
            <a
              href={getArtifactDownloadUrl(runId, 'summary.md')}
              download
              className="text-xs text-sage-700 font-semibold hover:text-sage-900 inline-flex items-center gap-1"
            >
              <Download className="w-3.5 h-3.5" />
              Download summary.md
            </a>
          </div>
          <Suspense fallback={<p className="text-xs text-stone-500">Loading report preview…</p>}>
            <ReportMarkdown source={reportMarkdown} />
          </Suspense>
        </div>
      ) : (
        <p className="text-sm text-stone-600 bg-white border border-surface-border rounded-2xl p-6">
          No Markdown summary report was generated for this run.
        </p>
      ))}
    </div>
  );
};
