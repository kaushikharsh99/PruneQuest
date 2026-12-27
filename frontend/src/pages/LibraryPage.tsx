import React, { useState, useEffect } from 'react';
import {
  Search,
  Filter,
  ArrowUpDown,
  X,
  Star,
  Copy,
  Trash2,
} from 'lucide-react';
import { BulkDeleteResponse, RunSummaryItem, StartOptimizationRequest } from '../types';
import {
  bulkDeleteRuns,
  compareRuns,
  deleteRun,
  fetchRunCloneConfig,
  fetchRunsPage,
  resumeRun,
  updateRunMetadata,
} from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import { RunDeleteAction } from '../components/RunDeleteAction';
import { isZeroBaselineRun } from '../utils/formatters';

interface LibraryPageProps {
  onNavigate: (tab: string, runId?: string) => void;
  onCloneConfig?: (config: Partial<StartOptimizationRequest>) => void;
}

const PAGE_SIZE = 20;

export const LibraryPage: React.FC<LibraryPageProps> = ({ onNavigate, onCloneConfig }) => {
  const [runs, setRuns] = useState<RunSummaryItem[]>([]);
  const [totalRuns, setTotalRuns] = useState<number>(0);
  const [pageOffset, setPageOffset] = useState<number>(0);
  const [pinnedOnly, setPinnedOnly] = useState<boolean>(false);
  const [loading, setLoading] = useState<boolean>(true);
  const [search, setSearch] = useState<string>('');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [sortKey, setSortKey] = useState<string>('newest');
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);
  const [deleting, setDeleting] = useState(false);
  const [resuming, setResuming] = useState(false);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [reloadTick, setReloadTick] = useState(0);

  // Compare & Bulk Delete State
  const [selectedForCompare, setSelectedForCompare] = useState<string[]>([]);
  const [bulkPreview, setBulkPreview] = useState<BulkDeleteResponse | null>(null);
  const [comparisonResult, setComparisonResult] = useState<any | null>(null);
  const [comparing, setComparing] = useState<boolean>(false);
  const [actionError, setActionError] = useState<string | null>(null);
  const incompatible = comparisonResult?.is_compatible === false;

  useEffect(() => {
    const controller = new AbortController();

    setLoading(true);
    setLoadError(null);

    fetchRunsPage({
      status: statusFilter === 'all' ? undefined : statusFilter,
      q: search.trim() || undefined,
      pinnedOnly,
      sort: sortKey,
      offset: pageOffset,
      limit: PAGE_SIZE,
      signal: controller.signal,
    })
      .then((page) => {
        if (!controller.signal.aborted) {
          setRuns(page.items);
          setTotalRuns(page.total);
        }
      })
      .catch((error) => {
        if (!controller.signal.aborted && error?.name !== 'AbortError') {
          setLoadError(error instanceof Error ? error.message : 'Failed to load runs.');
        }
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setLoading(false);
        }
      });

    return () => {
      controller.abort();
    };
  }, [statusFilter, search, pinnedOnly, sortKey, pageOffset, reloadTick]);

  const handleTogglePin = async (run: RunSummaryItem) => {
    setActionError(null);
    try {
      const next = !run.pinned;
      await updateRunMetadata(run.run_id, { pinned: next });
      setRuns((items) => items.map((r) => (r.run_id === run.run_id ? { ...r, pinned: next } : r)));
    } catch (e: any) {
      setActionError(`Could not update pin: ${e.message}`);
    }
  };

  const handleClone = async (runId: string) => {
    if (!onCloneConfig) return;
    setActionError(null);
    try {
      const res = await fetchRunCloneConfig(runId);
      onCloneConfig(res.config);
    } catch (e: any) {
      setActionError(`Could not clone config: ${e.message}`);
    }
  };

  const handlePreviewBulkDelete = async () => {
    if (selectedForCompare.length === 0) return;
    setActionError(null);
    try {
      const res = await bulkDeleteRuns(selectedForCompare, true);
      setBulkPreview(res);
    } catch (e: any) {
      setActionError(`Bulk delete preview failed: ${e.message}`);
    }
  };

  const handleExecuteBulkDelete = async () => {
    if (!bulkPreview || bulkPreview.deletable.length === 0) return;
    setDeleting(true);
    setActionError(null);
    try {
      await bulkDeleteRuns(
        bulkPreview.deletable.map((d) => d.run_id),
        false
      );
      setBulkPreview(null);
      setSelectedForCompare([]);
      setReloadTick((n) => n + 1);
    } catch (e: any) {
      setActionError(`Bulk delete failed: ${e.message}`);
    } finally {
      setDeleting(false);
    }
  };

  const handleResume = async (runId: string) => {
    setResuming(true);
    setConfirmDeleteId(null);
    setActionError(null);
    try {
      const res = await resumeRun(runId);
      onNavigate('running', res.run_id);
    } catch (e: any) {
      setActionError(`Could not resume run: ${e.message}`);
    } finally {
      setResuming(false);
    }
  };

  const handleDelete = async (runId: string) => {
    if (confirmDeleteId !== runId || deleting || comparing || resuming) return;
    setDeleting(true);
    setActionError(null);
    try {
      await deleteRun(runId);
      setRuns((items) => items.filter((run) => run.run_id !== runId));
      setSelectedForCompare((ids) => ids.filter((id) => id !== runId));
      if (comparisonResult?.run_a.run_id === runId || comparisonResult?.run_b.run_id === runId) {
        setComparisonResult(null);
      }
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setActionError(`Could not delete run ${runId}: ${message}`);
    } finally {
      setConfirmDeleteId(null);
      setDeleting(false);
    }
  };

  const handleToggleCompare = (runId: string) => {
    setBulkPreview(null);
    if (selectedForCompare.includes(runId)) {
      setSelectedForCompare(selectedForCompare.filter((id) => id !== runId));
    } else {
      setSelectedForCompare([...selectedForCompare, runId]);
    }
  };

  const handleRunComparison = async () => {
    if (selectedForCompare.length !== 2) return;
    setComparing(true);
    setActionError(null);
    try {
      const res = await compareRuns(selectedForCompare[0], selectedForCompare[1]);
      setComparisonResult(res);
    } catch (e: any) {
      setActionError(`Comparison failed: ${e.message}`);
    } finally {
      setComparing(false);
    }
  };

  // Runs are already filtered, searched, sorted, and paginated server-side
  const filteredRuns = runs;

  return (
    <div className="max-w-6xl mx-auto space-y-6">
      {loadError && (
        <div role="alert" className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center justify-between gap-3">
          <span>Could not load experiment runs: {loadError}</span>
          <button
            type="button"
            onClick={() => setReloadTick((n) => n + 1)}
            className="font-semibold underline flex-shrink-0"
          >
            Retry
          </button>
        </div>
      )}
      {actionError && (
        <div role="alert" className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center justify-between">
          <span>{actionError}</span>
          <button onClick={() => setActionError(null)} className="font-semibold underline ml-4">Dismiss</button>
        </div>
      )}
      {/* Header */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4">
        <div>
          <h1 className="text-2xl sm:text-3xl font-extrabold text-stone-900 tracking-tight">
            Experiment Library
          </h1>
          <p className="text-xs text-stone-500 mt-1">
            Search, compare, inspect, and resume previous optimization runs
          </p>
        </div>

        {/* Compare & Bulk Delete Action Bar */}
        {selectedForCompare.length > 0 && (
          <div className="flex flex-wrap items-center gap-2 bg-sage-50 border border-sage-200 px-4 py-2 rounded-xl text-xs">
            <span className="font-semibold text-sage-900">
              Selected ({selectedForCompare.length})
            </span>
            {selectedForCompare.length === 2 && (
              <button
                onClick={handleRunComparison}
                disabled={comparing || deleting}
                className="bg-sage-700 hover:bg-sage-800 text-white font-semibold px-3 py-1 rounded-lg transition-colors"
              >
                {comparing ? 'Comparing...' : 'Compare Side-by-Side'}
              </button>
            )}
            <button
              type="button"
              onClick={handlePreviewBulkDelete}
              disabled={deleting}
              className="inline-flex items-center gap-1 bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 font-semibold px-2.5 py-1 rounded-lg"
            >
              <Trash2 className="w-3 h-3" />
              Bulk Delete
            </button>
            <button
              onClick={() => { setSelectedForCompare([]); setBulkPreview(null); }}
              className="text-stone-400 hover:text-stone-600"
            >
              <X className="w-4 h-4" />
            </button>
          </div>
        )}
      </div>

      {bulkPreview && (
        <div role="alert" className="bg-rose-50 border border-rose-200 rounded-xl p-4 text-xs flex flex-wrap items-center justify-between gap-3">
          <div className="space-y-0.5 text-rose-900">
            <p className="font-bold">
              Delete {bulkPreview.deletable.length} run(s) to reclaim {bulkPreview.reclaim_mb.toFixed(2)} MB?
            </p>
            {bulkPreview.skipped.length > 0 && (
              <p className="text-rose-700">
                Skipping {bulkPreview.skipped.length} active/unavailable run(s).
              </p>
            )}
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={deleting || bulkPreview.deletable.length === 0}
              onClick={handleExecuteBulkDelete}
              className="bg-rose-700 hover:bg-rose-800 text-white font-semibold px-3 py-1.5 rounded-lg disabled:opacity-40"
            >
              {deleting ? 'Deleting…' : 'Confirm Bulk Delete'}
            </button>
            <button
              type="button"
              onClick={() => setBulkPreview(null)}
              className="bg-white border border-surface-border text-stone-700 font-semibold px-3 py-1.5 rounded-lg"
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      {/* Comparison Modal / Panel */}
      {comparisonResult && (
        <div className="bg-white border-2 border-sage-300 rounded-2xl p-6 shadow-md space-y-4">
          <div className="flex items-center justify-between">
            <h2 className="text-sm font-bold text-stone-900">
              Side-by-Side Run Comparison: {comparisonResult.run_a.run_id} vs{' '}
              {comparisonResult.run_b.run_id}
            </h2>
            <button
              aria-label="Close comparison"
              onClick={() => setComparisonResult(null)}
              className="text-stone-400 hover:text-stone-600"
            >
              <X className="w-4 h-4" />
            </button>
          </div>

          <div className="grid grid-cols-2 gap-4 text-xs">
            {/* Run A */}
            <div className="p-4 bg-surface-50 border border-surface-border rounded-xl space-y-2">
              <span className="font-bold text-stone-900 block font-mono text-sm">
                {comparisonResult.run_a.run_id}
              </span>
              <p className="text-stone-600">Model: {comparisonResult.run_a.model_id}</p>
              <p className="text-stone-600">Benchmark: {comparisonResult.run_a.benchmark}</p>
              <div className="pt-2 border-t border-surface-border space-y-1">
                <p>
                  Compression:{' '}
                  <span className="font-bold">
                    -{comparisonResult.run_a.compression_pct.toFixed(1)}%
                  </span>
                </p>
                <p>
                  Retention:{' '}
                  <span className="font-bold">
                    {isZeroBaselineRun(comparisonResult.run_a)
                      ? 'N/A (0.0% base)'
                      : `${comparisonResult.run_a.accuracy_retention_pct.toFixed(1)}%`}
                  </span>
                </p>
                <p>
                  Accuracy:{' '}
                  <span className="font-bold">
                    {(comparisonResult.run_a.final_accuracy * 100).toFixed(1)}%
                  </span>
                </p>
              </div>
            </div>

            {/* Run B */}
            <div className="p-4 bg-surface-50 border border-surface-border rounded-xl space-y-2">
              <span className="font-bold text-stone-900 block font-mono text-sm">
                {comparisonResult.run_b.run_id}
              </span>
              <p className="text-stone-600">Model: {comparisonResult.run_b.model_id}</p>
              <p className="text-stone-600">Benchmark: {comparisonResult.run_b.benchmark}</p>
              <div className="pt-2 border-t border-surface-border space-y-1">
                <p>
                  Compression:{' '}
                  <span className="font-bold">
                    -{comparisonResult.run_b.compression_pct.toFixed(1)}%
                  </span>
                </p>
                <p>
                  Retention:{' '}
                  <span className="font-bold">
                    {isZeroBaselineRun(comparisonResult.run_b)
                      ? 'N/A (0.0% base)'
                      : `${comparisonResult.run_b.accuracy_retention_pct.toFixed(1)}%`}
                  </span>
                </p>
                <p>
                  Accuracy:{' '}
                  <span className="font-bold">
                    {(comparisonResult.run_b.final_accuracy * 100).toFixed(1)}%
                  </span>
                </p>
              </div>
            </div>
          </div>

          <div
            role="status"
            className={`border p-3 rounded-xl text-xs space-y-1 ${
              incompatible
                ? 'bg-amber-50 border-amber-300 text-amber-900'
                : 'bg-sage-50 border-sage-200 text-sage-900'
            }`}
          >
            <span className="font-bold">
              {incompatible ? 'Incompatible runs — Delta Summary for reference only' : 'Delta Summary:'}
            </span>
            <p>
              Compression Difference:{' '}
              <span className="font-semibold">{comparisonResult.compression_diff_pct}%</span> •
              Accuracy Retention Difference:{' '}
              <span className="font-semibold">{comparisonResult.retention_diff_pct}%</span>
            </p>
            {(comparisonResult.compatibility_notes?.length ?? 0) > 0 && (
              <p className="text-amber-800">
                Notice: {comparisonResult.compatibility_notes.join(' • ')}
              </p>
            )}
          </div>
        </div>
      )}

      {/* Filter and Search Bar */}
      <div className="bg-white border border-surface-border rounded-xl p-4 shadow-sm flex flex-col sm:flex-row items-center justify-between gap-3 text-xs">
        {/* Search */}
        <div className="relative w-full sm:w-80">
          <Search className="w-4 h-4 text-stone-400 absolute left-3 top-2.5" />
          <input
            type="text"
            value={search}
            onChange={(e) => {
              setSearch(e.target.value);
              setPageOffset(0);
              if (!deleting) setConfirmDeleteId(null);
            }}
            placeholder="Search by model, run ID, label, notes, or tag..."
            className="w-full pl-9 pr-4 py-2 rounded-lg border border-surface-border bg-surface-50 focus:bg-white focus:outline-none focus:ring-2 focus:ring-sage-500"
          />
        </div>

        {/* Status Filter & Sort Controls */}
        <div className="flex flex-wrap items-center gap-3 w-full sm:w-auto justify-end">
          <label className="inline-flex items-center gap-1.5 text-stone-700 cursor-pointer">
            <input
              type="checkbox"
              checked={pinnedOnly}
              onChange={(e) => { setPinnedOnly(e.target.checked); setPageOffset(0); }}
              className="rounded accent-sage-700"
            />
            <span>Pinned only</span>
          </label>
          <div className="flex items-center gap-1.5">
            <Filter className="w-3.5 h-3.5 text-stone-400" />
            <select
              value={statusFilter}
              disabled={deleting}
              onChange={(e) => {
                setConfirmDeleteId(null);
                setPageOffset(0);
                setStatusFilter(e.target.value);
              }}
              className="px-2.5 py-1.5 rounded-lg border border-surface-border bg-surface-50 focus:outline-none"
            >
              <option value="all">All Statuses</option>
              <option value="completed">Completed</option>
              <option value="running">Running</option>
              <option value="interrupted">Interrupted</option>
              <option value="failed">Failed</option>
            </select>
          </div>

          <div className="flex items-center gap-1.5">
            <ArrowUpDown className="w-3.5 h-3.5 text-stone-400" />
            <select
              value={sortKey}
              onChange={(e) => setSortKey(e.target.value)}
              className="px-2.5 py-1.5 rounded-lg border border-surface-border bg-surface-50 focus:outline-none"
            >
              <option value="newest">Newest First</option>
              <option value="oldest">Oldest First</option>
              <option value="compression">Highest Compression</option>
              <option value="retention">Highest Retention</option>
            </select>
          </div>
        </div>
      </div>

      {/* Runs Table */}
      <div className="bg-white border border-surface-border rounded-xl shadow-sm overflow-hidden">
        {loading ? (
          <div className="text-center py-16">
            <span className="w-6 h-6 border-2 border-sage-600 border-t-transparent rounded-full animate-spin inline-block" />
            <p className="text-xs text-stone-500 mt-2">Scanning run directories...</p>
          </div>
        ) : filteredRuns.length === 0 ? (
          <div className="text-center py-16 text-stone-500 text-xs">
            No optimization runs found matching current filter.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-stone-600">
              <thead className="bg-surface-100 text-stone-500 uppercase tracking-wider text-[11px] border-b border-surface-border">
                <tr>
                  <th className="py-3 px-3 w-8">
                    <span className="sr-only">Select</span>
                  </th>
                  <th className="py-3 px-3">Run ID</th>
                  <th className="py-3 px-3">Model</th>
                  <th className="py-3 px-3">Benchmark</th>
                  <th className="py-3 px-3">Strategy</th>
                  <th className="py-3 px-3">Compression</th>
                  <th className="py-3 px-3">Retention</th>
                  <th className="py-3 px-3">Status</th>
                  <th className="py-3 px-3 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-surface-border">
                {filteredRuns.map((run) => (
                  <tr key={run.run_id} className="hover:bg-surface-50 transition-colors">
                    <td className="py-3 px-3">
                      <input
                        type="checkbox"
                        aria-label={`Select run ${run.run_id} for comparison`}
                        checked={selectedForCompare.includes(run.run_id)}
                        onChange={() => handleToggleCompare(run.run_id)}
                        className="rounded accent-sage-700 cursor-pointer"
                      />
                    </td>
                    <td className="py-3 px-3 font-mono font-medium text-stone-900">
                      <div className="flex items-center gap-1.5">
                        <button
                          type="button"
                          aria-label={run.pinned ? `Unpin ${run.run_id}` : `Pin ${run.run_id}`}
                          onClick={() => handleTogglePin(run)}
                          className={run.pinned ? 'text-amber-500' : 'text-stone-300 hover:text-amber-500'}
                        >
                          <Star className={`w-3.5 h-3.5 ${run.pinned ? 'fill-current' : ''}`} />
                        </button>
                        <div>
                          <div className="font-semibold">{run.display_name || run.run_id}</div>
                          {run.display_name && (
                            <div className="text-[10px] text-stone-400">{run.run_id}</div>
                          )}
                          {(run.tags?.length ?? 0) > 0 && (
                            <div className="flex flex-wrap gap-1 mt-0.5 font-sans">
                              {run.tags!.map((tag) => (
                                <span
                                  key={tag}
                                  className="px-1.5 py-0.2 rounded bg-sage-50 border border-sage-200 text-[10px] text-sage-800"
                                >
                                  {tag}
                                </span>
                              ))}
                            </div>
                          )}
                        </div>
                      </div>
                    </td>
                    <td className="py-3 px-3 font-medium text-stone-800">{run.model_id}</td>
                    <td className="py-3 px-3">{run.benchmark}</td>
                    <td className="py-3 px-3 uppercase text-[10px] font-semibold text-stone-500">
                      {run.strategy}
                    </td>
                    <td className="py-3 px-3 font-semibold text-stone-900">
                      {run.compression_pct > 0 ? `-${run.compression_pct.toFixed(1)}%` : '—'}
                    </td>
                    <td className="py-3 px-3 font-semibold text-stone-900">
                      {isZeroBaselineRun(run) ? (
                        <span className="text-amber-800" title="Baseline accuracy was 0.0%">N/A</span>
                      ) : run.accuracy_retention_pct != null &&
                        (run.accuracy_retention_pct > 0 || run.status === 'completed' || run.status === 'failed') ? (
                        `${run.accuracy_retention_pct.toFixed(1)}%`
                      ) : (
                        '—'
                      )}
                    </td>
                    <td className="py-3 px-3">
                      <StatusBadge status={run.status} size="sm" />
                    </td>
                    <td className="py-3 px-3 text-right space-x-2 whitespace-nowrap">
                      {run.resumable && confirmDeleteId !== run.run_id && (
                        <button
                          onClick={() => handleResume(run.run_id)}
                          disabled={resuming || deleting}
                          className="text-amber-700 hover:text-amber-900 font-semibold disabled:opacity-50"
                          title="Resume optimization from last verified checkpoint"
                        >
                          Resume
                        </button>
                      )}
                      {onCloneConfig && confirmDeleteId !== run.run_id && (
                        <button
                          type="button"
                          onClick={() => handleClone(run.run_id)}
                          className="inline-flex items-center gap-0.5 text-stone-600 hover:text-stone-900 font-semibold"
                          title="Clone config to a new optimization run"
                        >
                          <Copy className="w-3 h-3" />
                          Clone
                        </button>
                      )}
                      <button
                        onClick={() => onNavigate('results', run.run_id)}
                        className="text-sage-700 hover:text-sage-900 font-semibold"
                      >
                        Details →
                      </button>
                      <RunDeleteAction
                        run={run}
                        confirming={confirmDeleteId === run.run_id}
                        busy={deleting || comparing || resuming}
                        deleting={deleting && confirmDeleteId === run.run_id}
                        onRequest={setConfirmDeleteId}
                        onDelete={handleDelete}
                      />
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
            <div className="flex items-center justify-between px-4 py-3 border-t border-surface-border bg-surface-50 text-xs text-stone-600">
              <span>
                Showing {totalRuns === 0 ? 0 : pageOffset + 1}–{Math.min(pageOffset + PAGE_SIZE, totalRuns)} of {totalRuns} runs
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  disabled={pageOffset === 0}
                  onClick={() => setPageOffset(Math.max(0, pageOffset - PAGE_SIZE))}
                  className="px-2.5 py-1 rounded border border-surface-border bg-white font-semibold disabled:opacity-40"
                >
                  Previous
                </button>
                <button
                  type="button"
                  disabled={pageOffset + PAGE_SIZE >= totalRuns}
                  onClick={() => setPageOffset(pageOffset + PAGE_SIZE)}
                  className="px-2.5 py-1 rounded border border-surface-border bg-white font-semibold disabled:opacity-40"
                >
                  Next
                </button>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
