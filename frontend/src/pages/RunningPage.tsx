import React, { useState, useEffect, useRef } from 'react';
import {
  Activity,
  Square,
  ArrowRight,
  CheckCircle2,
  XCircle,
  AlertTriangle,
  Layers,
  Zap,
  ShieldCheck,
  RotateCcw,
  Download,
  Clock,
} from 'lucide-react';
import { RunDetailItem, OptimizationEventPayload } from '../types';
import { fetchRunDetails, cancelRun } from '../services/api';
import { StatusBadge } from '../components/StatusBadge';
import { MetricCard } from '../components/MetricCard';
import { ZeroBaselineBanner } from '../components/ZeroBaselineBanner';
import { RUN_PHASES, derivePhaseIndex, formatElapsedSeconds } from '../utils/runPhases';

const MAX_DISPLAY_EVENTS = 250;

function summarizePayload(payload: Record<string, any>): string {
  const parts: string[] = [];
  for (const [key, value] of Object.entries(payload)) {
    if (value === null || value === undefined || value === '') continue;
    const formatted =
      typeof value === 'number'
        ? Number.isInteger(value)
          ? String(value)
          : value.toFixed(3)
        : typeof value === 'object'
          ? '[object]'
          : String(value).slice(0, 60);
    parts.push(`${key}: ${formatted}`);
    if (parts.length >= 4) break;
  }
  return parts.join(' · ');
}

interface RunningPageProps {
  runId: string;
  onNavigate: (tab: string, runId?: string) => void;
}

export const RunningPage: React.FC<RunningPageProps> = ({ runId, onNavigate }) => {
  const [runDetails, setRunDetails] = useState<RunDetailItem | null>(null);
  const [events, setEvents] = useState<OptimizationEventPayload[]>([]);
  const [droppedEvents, setDroppedEvents] = useState<number>(0);
  const [connected, setConnected] = useState<boolean>(false);
  const [cancelling, setCancelling] = useState<boolean>(false);
  const [confirmCancel, setConfirmCancel] = useState<boolean>(false);
  const [cancelError, setCancelError] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [eventFilter, setEventFilter] = useState<'all' | 'accepted' | 'rejected' | 'alert'>('all');
  const [eventQuery, setEventQuery] = useState<string>('');
  const [nowMs, setNowMs] = useState<number>(() => Date.now());

  const eventSourceRef = useRef<EventSource | null>(null);
  const lastEventIdRef = useRef<number>(0);
  const seenEventKeysRef = useRef<Set<string>>(new Set());

  // Poll basic run details
  const loadDetails = async () => {
    try {
      const data = await fetchRunDetails(runId);
      setRunDetails(data);
    } catch (e: any) {
      setError(e.message);
    }
  };

  const isTerminal =
    runDetails?.status === 'completed' ||
    runDetails?.status === 'interrupted' ||
    runDetails?.status === 'failed';

  useEffect(() => {
    loadDetails();
    if (isTerminal) return;
    const interval = setInterval(loadDetails, 3000);
    const clock = setInterval(() => setNowMs(Date.now()), 1000);
    return () => {
      clearInterval(interval);
      clearInterval(clock);
    };
  }, [runId, isTerminal]);

  // Connect SSE for real-time streaming
  useEffect(() => {
    let active = true;

    const connectSSE = () => {
      const url = `/api/v1/runs/${encodeURIComponent(runId)}/events?last_event_id=${lastEventIdRef.current}`;
      const es = new EventSource(url);
      eventSourceRef.current = es;

      es.onopen = () => {
        if (active) setConnected(true);
      };

      es.onmessage = (msg) => {
        if (!active) return;
        try {
          const evData: OptimizationEventPayload = JSON.parse(msg.data);
          if (msg.lastEventId) {
            const parsed = Number.parseInt(msg.lastEventId, 10);
            if (Number.isFinite(parsed)) {
              lastEventIdRef.current = parsed;
            }
          }
          const dedupKey =
            evData.event_id ||
            (evData.sequence !== undefined
              ? `seq:${evData.sequence}`
              : `${evData.event_type}:${evData.timestamp}:${msg.lastEventId || ''}`);
          if (seenEventKeysRef.current.has(dedupKey)) return;
          seenEventKeysRef.current.add(dedupKey);
          setEvents((prev) => {
            if (prev.length >= MAX_DISPLAY_EVENTS) {
              setDroppedEvents((count) => count + 1);
              return [...prev.slice(prev.length - MAX_DISPLAY_EVENTS + 1), evData];
            }
            return [...prev, evData];
          });
        } catch (e) {
          console.error('SSE parse error:', e);
        }
      };

      es.addEventListener('end', () => {
        // A server-sent end marks the run's stream as finished. Closing the
        // source here prevents EventSource from reconnecting after EOF.
        es.close();
        if (active) {
          setConnected(false);
          loadDetails();
        }
      });

      es.onerror = () => {
        if (active) setConnected(false);
      };
    };

    connectSSE();

    return () => {
      active = false;
      if (eventSourceRef.current) {
        eventSourceRef.current.close();
      }
    };
  }, [runId]);

  const handleCancel = async () => {
    setCancelling(true);
    setCancelError(null);
    try {
      await cancelRun(runId);
      setConfirmCancel(false);
      loadDetails();
    } catch (e: any) {
      setCancelError(`Could not cancel: ${e.message}`);
    } finally {
      setCancelling(false);
    }
  };

  // Build live iteration rows and chart points from candidate/validation events
  const iterationRows = events
    .filter((ev) => {
      const t = (ev.event_type || ev.category || '').toLowerCase();
      return t === 'candidate_accepted' || t === 'candidate_rejected' || t === 'validation_completed';
    })
    .map((ev, i) => {
      const t = (ev.event_type || ev.category || '').toLowerCase();
      const p = ev.payload || {};
      const comp = Number(p.compression_pct ?? 0);
      const ret = Number(
        p.accuracy_retention_pct ??
          (p.accuracy_retention !== undefined
            ? p.accuracy_retention <= 1.0
              ? p.accuracy_retention * 100
              : p.accuracy_retention
            : 100.0)
      );
      return {
        key: ev.event_id || i,
        step: p.candidate_index ?? i + 1,
        type: t,
        op: p.operation_description || p.candidate_id || t,
        compressionPct: comp,
        retentionPct: ret,
        status: t === 'candidate_accepted' ? 'accepted' : t === 'candidate_rejected' ? 'rejected' : (p.passed ? 'validated' : 'failed'),
      };
    });

  // Extract latest metrics from events or details
  const lastRetentionEvent = [...events].reverse().find(
    (ev) => ev?.payload?.accuracy_retention_pct !== undefined || ev?.payload?.accuracy_retention !== undefined
  );
  const liveRetention = lastRetentionEvent?.payload?.accuracy_retention_pct !== undefined
    ? Number(lastRetentionEvent.payload.accuracy_retention_pct)
    : (lastRetentionEvent?.payload?.accuracy_retention !== undefined
        ? (Number(lastRetentionEvent.payload.accuracy_retention) <= 1.0
            ? Number(lastRetentionEvent.payload.accuracy_retention) * 100
            : Number(lastRetentionEvent.payload.accuracy_retention))
        : undefined);
  const lastEvent = events[events.length - 1];
  const detailRetention = runDetails?.accuracy_retention_pct;
  const baselineEvent = [...events].reverse().find(
    (ev) => (ev.event_type || ev.category || '').toLowerCase() === 'baseline_completed'
  );
  const zeroBaseline =
    Boolean(baselineEvent?.payload?.zero_baseline) ||
    (baselineEvent !== undefined && Number(baselineEvent?.payload?.accuracy ?? 0) <= 0) ||
    Boolean(
      runDetails &&
        runDetails.original_parameters > 0 &&
        runDetails.baseline_accuracy <= 0 &&
        isTerminal
    );
  const measuredRetention =
    zeroBaseline
      ? 0
      : detailRetention !== undefined && detailRetention !== null && (isTerminal || detailRetention > 0)
        ? detailRetention
        : (liveRetention ?? detailRetention ?? 100.0);
  const currentParams =
    runDetails?.final_parameters ||
    lastEvent?.payload?.current_params ||
    runDetails?.original_parameters ||
    0;
  const compressionPct =
    runDetails?.compression_pct ||
    lastEvent?.payload?.compression_pct ||
    lastEvent?.payload?.best_compression ||
    0.0;
  const activePhaseIdx = derivePhaseIndex(events, runDetails?.status);
  const createdMs = runDetails?.created_at ? Date.parse(runDetails.created_at) : NaN;
  const elapsedSec = isTerminal && runDetails?.elapsed_time_sec
    ? runDetails.elapsed_time_sec
    : Number.isFinite(createdMs)
      ? Math.max(0, (nowMs - createdMs) / 1000)
      : 0;
  const retentionTargetPct = runDetails?.retention_target_pct ?? 99.0;
  const filteredEvents = events.filter((ev) => {
    const name = (ev.event_type || ev.category || '').toLowerCase();
    if (eventFilter === 'accepted' && !name.includes('accepted')) return false;
    if (eventFilter === 'rejected' && !name.includes('rejected')) return false;
    if (
      eventFilter === 'alert' &&
      !(name.includes('rollback') || name.includes('step_back') || name.includes('fail') || name.includes('interrupt'))
    ) {
      return false;
    }
    const q = eventQuery.trim().toLowerCase();
    if (!q) return true;
    return `${ev.phase || ''} ${ev.event_type || ''} ${JSON.stringify(ev.payload || {})}`.toLowerCase().includes(q);
  });

  const handleDownloadLog = () => {
    const content = events.map((ev) => JSON.stringify(ev)).join('\n') + '\n';
    const blob = new Blob([content], { type: 'application/x-ndjson' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${runId}_events.jsonl`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="max-w-5xl mx-auto space-y-6">
      {error && (
        <div className="bg-rose-50 border border-rose-200 text-rose-800 text-xs p-3 rounded-xl flex items-center justify-between">
          <span>Failed to refresh run details: {error}</span>
          <button onClick={() => setError(null)} className="font-semibold underline">Dismiss</button>
        </div>
      )}

      {/* Top Banner / Breadcrumb */}
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-4 bg-white border border-surface-border rounded-2xl p-6 shadow-sm">
        <div>
          <div className="flex items-center gap-2 mb-1.5">
            <span className="font-mono text-xs text-stone-400">Run: {runId}</span>
            {runDetails && <StatusBadge status={runDetails.status} size="sm" />}
            <span
              className={`inline-flex items-center gap-1 text-[11px] px-2 py-0.5 rounded-full ${
                connected
                  ? 'bg-emerald-50 text-emerald-700'
                  : 'bg-stone-100 text-stone-500'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  connected ? 'bg-emerald-500 animate-ping' : 'bg-stone-400'
                }`}
              />
              {connected ? 'Live Stream Active' : 'Disconnected'}
            </span>
          </div>
          <h1 className="text-xl sm:text-2xl font-bold text-stone-900 tracking-tight">
            {runDetails?.model_id || 'Optimizing Model'}
          </h1>
          <p className="text-xs text-stone-500 mt-0.5">
            Benchmark: <span className="font-semibold text-stone-700">{runDetails?.benchmark}</span> •
            Preset: <span className="capitalize">{runDetails?.preset}</span> • Device:{' '}
            <span className="font-mono">{runDetails?.device}</span>
          </p>
        </div>

        {/* Action Buttons */}
        <div className="flex items-center gap-3">
          {!isTerminal && !confirmCancel && (
            <button
              onClick={() => setConfirmCancel(true)}
              disabled={cancelling || runDetails?.status === 'cancelling'}
              className="inline-flex items-center gap-1.5 bg-rose-50 hover:bg-rose-100 text-rose-800 border border-rose-200 text-xs font-semibold px-4 py-2 rounded-xl transition-colors disabled:opacity-50"
            >
              <Square className="w-3.5 h-3.5 fill-current" />
              <span>{cancelling ? 'Stopping...' : 'Stop Safely'}</span>
            </button>
          )}
          {!isTerminal && confirmCancel && (
            <div className="flex items-center gap-2 bg-rose-50 border border-rose-200 rounded-xl px-3 py-1.5">
              <span className="text-xs font-medium text-rose-900">Preserve best checkpoint & stop?</span>
              <button
                onClick={handleCancel}
                disabled={cancelling}
                className="bg-rose-700 hover:bg-rose-800 text-white text-xs font-semibold px-3 py-1 rounded-lg disabled:opacity-50"
              >
                {cancelling ? 'Stopping...' : 'Confirm Stop'}
              </button>
              <button
                onClick={() => setConfirmCancel(false)}
                disabled={cancelling}
                className="bg-white hover:bg-stone-50 text-stone-700 border border-stone-200 text-xs font-semibold px-2.5 py-1 rounded-lg"
              >
                Keep Running
              </button>
            </div>
          )}

          {isTerminal && (
            <button
              onClick={() => onNavigate('results', runId)}
              className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-4 py-2 rounded-xl shadow-sm transition-colors"
            >
              <span>View Full Results</span>
              <ArrowRight className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Phase Stepper & Elapsed Timer (#243) */}
      <div className="bg-white border border-surface-border rounded-2xl p-5 shadow-sm space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <span className="font-bold text-stone-800">Optimization Pipeline Progress</span>
          <span className="inline-flex items-center gap-1 font-mono text-stone-500">
            <Clock className="w-3.5 h-3.5 text-sage-700" />
            Elapsed: {formatElapsedSeconds(elapsedSec)}
            {!isTerminal && iterationRows.length >= 2 && (
              <span className="ml-2 text-stone-400">
                (~{formatElapsedSeconds(Math.max(15, (elapsedSec / iterationRows.length) * 2))} / next steps)
              </span>
            )}
          </span>
        </div>
        <ol className="grid grid-cols-7 gap-1.5 text-[11px]">
          {RUN_PHASES.map((phase, idx) => {
            const done = idx < activePhaseIdx || (isTerminal && runDetails?.status === 'completed');
            const current = idx === activePhaseIdx && !done;
            return (
              <li
                key={phase}
                className={`rounded-lg px-2 py-1.5 text-center font-semibold border transition-colors truncate ${
                  done
                    ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
                    : current
                      ? 'bg-sage-100 border-sage-400 text-sage-900'
                      : 'bg-surface-50 border-surface-border text-stone-400'
                }`}
              >
                {phase}
              </li>
            );
          })}
        </ol>
      </div>

      {/* KPI Cards Grid */}
      {zeroBaseline && <ZeroBaselineBanner benchmark={runDetails?.benchmark} />}
      {cancelError && (
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center justify-between">
          <span>{cancelError}</span>
          <button onClick={() => setCancelError(null)} className="font-semibold underline ml-4">Dismiss</button>
        </div>
      )}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
        <MetricCard
          variant="compact"
          label="Compression"
          value={compressionPct > 0 ? `-${compressionPct.toFixed(1)}%` : '0.0%'}
          subtext="Total parameter reduction"
          icon={<Zap className="w-4 h-4 text-sage-600" />}
        />
        <MetricCard
          variant="compact"
          label="Retention"
          value={zeroBaseline ? 'N/A' : measuredRetention > 0 ? `${measuredRetention.toFixed(1)}%` : '—'}
          subtext={`Target: ≥ ${runDetails?.retention_target_pct ?? 99.0}%`}
          icon={<ShieldCheck className="w-4 h-4 text-sage-600" />}
        />
        <MetricCard
          variant="compact"
          label="Active Params"
          value={currentParams > 0 ? `${(currentParams / 1e9).toFixed(2)}B` : '—'}
          subtext={`Base: ${runDetails?.original_parameters ? `${(runDetails.original_parameters / 1e9).toFixed(2)}B` : '—'}`}
          icon={<Layers className="w-4 h-4 text-sage-600" />}
        />
        <MetricCard
          variant="compact"
          label="Benchmark Score"
          value={
            runDetails?.final_accuracy != null
              ? `${(runDetails.final_accuracy * 100).toFixed(1)}%`
              : runDetails?.baseline_accuracy != null
                ? `${(runDetails.baseline_accuracy * 100).toFixed(1)}%`
                : 'Testing...'
          }
          subtext={`Baseline: ${
            runDetails?.baseline_accuracy != null
              ? `${(runDetails.baseline_accuracy * 100).toFixed(1)}%`
              : 'Establishing'
          }`}
          icon={<Activity className="w-4 h-4 text-sage-600" />}
        />
      </div>

      {/* Live Compression vs Retention Chart & Iteration Table */}
      {iterationRows.length > 0 && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          <div className="bg-white border border-surface-border rounded-2xl p-5 shadow-sm">
            <h2 className="text-sm font-bold text-stone-900 mb-1">Compression vs Retention</h2>
            <p className="text-xs text-stone-500 mb-3">Live trajectory across evaluated candidates</p>
            <svg viewBox="0 0 320 160" className="w-full h-40 bg-surface-50 rounded-xl border border-surface-border">
              <line x1="36" y1="130" x2="304" y2="130" stroke="#d6d3d1" strokeWidth="1" />
              <line x1="36" y1="16" x2="36" y2="130" stroke="#d6d3d1" strokeWidth="1" />
              <text x="8" y="24" fontSize="9" fill="#78716c">100%</text>
              <text x="12" y="130" fontSize="9" fill="#78716c">0%</text>
              <text x="145" y="150" fontSize="9" fill="#78716c">Compression %</text>
              {/* Target retention floor dashed line */}
              <line
                x1="36"
                y1={130 - Math.min(105, Math.max(0, retentionTargetPct)) * 1.05}
                x2="304"
                y2={130 - Math.min(105, Math.max(0, retentionTargetPct)) * 1.05}
                stroke="#486d4c"
                strokeWidth="1"
                strokeDasharray="4 3"
              />
              {iterationRows.map((pt) => {
                const cx = 36 + Math.min(100, Math.max(0, pt.compressionPct)) * 2.6;
                const cy = 130 - Math.min(105, Math.max(0, pt.retentionPct)) * 1.05;
                const fill = pt.status === 'accepted' ? '#059669' : pt.status === 'rejected' ? '#e11d48' : '#0284c7';
                return (
                  <circle key={pt.key} cx={cx} cy={cy} r="4.5" fill={fill} opacity="0.9">
                    <title>{`Step ${pt.step}: ${pt.op} (-${pt.compressionPct.toFixed(1)}%, ${pt.retentionPct.toFixed(1)}% ret.)`}</title>
                  </circle>
                );
              })}
            </svg>
          </div>
          <div className="bg-white border border-surface-border rounded-2xl p-5 shadow-sm overflow-x-auto">
            <h2 className="text-sm font-bold text-stone-900 mb-1">Candidate Iterations</h2>
            <p className="text-xs text-stone-500 mb-3">Accepted and rejected candidate evaluations</p>
            <table className="w-full text-left text-xs">
              <thead>
                <tr className="border-b border-surface-border text-stone-500">
                  <th className="py-1.5 pr-2">Step</th>
                  <th className="py-1.5 pr-2">Operation</th>
                  <th className="py-1.5 pr-2">Pruned</th>
                  <th className="py-1.5 pr-2">Retention</th>
                  <th className="py-1.5">Status</th>
                </tr>
              </thead>
              <tbody>
                {iterationRows.slice(-8).map((row) => (
                  <tr key={row.key} className="border-b border-surface-border/60">
                    <td className="py-1.5 pr-2 font-mono">{row.step}</td>
                    <td className="py-1.5 pr-2 truncate max-w-[160px]">{row.op}</td>
                    <td className="py-1.5 pr-2 font-mono">-{row.compressionPct.toFixed(1)}%</td>
                    <td className="py-1.5 pr-2 font-mono">{row.retentionPct.toFixed(1)}%</td>
                    <td className="py-1.5 capitalize font-semibold">{row.status}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {/* Real-time Event Stream / Timeline */}
      <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-sm font-bold text-stone-900">Optimization Lifecycle Events</h2>
            <p className="text-xs text-stone-500">Live SSE stream directly from the optimization engine</p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <span className="text-xs text-stone-400">
              {filteredEvents.length}/{events.length} shown{droppedEvents > 0 ? ` (${droppedEvents} older trimmed)` : ''}
            </span>
            {events.length > 0 && (
              <button
                type="button"
                onClick={handleDownloadLog}
                className="inline-flex items-center gap-1 rounded-lg border border-surface-border bg-surface-50 hover:bg-surface-100 px-2.5 py-1 text-[11px] font-semibold text-stone-700"
              >
                <Download className="w-3 h-3" />
                Download Log
              </button>
            )}
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
          <div className="flex flex-wrap gap-1.5">
            {(
              [
                ['all', 'All'],
                ['accepted', 'Accepted'],
                ['rejected', 'Rejected'],
                ['alert', 'Rollback / Errors'],
              ] as const
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                onClick={() => setEventFilter(key)}
                className={`px-2.5 py-1 rounded-full border text-[11px] font-semibold ${
                  eventFilter === key
                    ? 'bg-sage-700 text-white border-sage-700'
                    : 'bg-surface-50 text-stone-600 border-surface-border'
                }`}
              >
                {label}
              </button>
            ))}
          </div>
          <input
            type="search"
            value={eventQuery}
            onChange={(e) => setEventQuery(e.target.value)}
            placeholder="Search events…"
            className="rounded-lg border border-surface-border bg-surface-50 px-2.5 py-1 text-xs w-48"
          />
        </div>

        <div className="border border-surface-border rounded-xl bg-surface-50 p-4 max-h-96 overflow-y-auto space-y-2 font-mono text-xs">
          {filteredEvents.length === 0 ? (
            <div className="text-center py-8 text-stone-400">
              {events.length === 0 && (
                <span className="w-3 h-3 rounded-full bg-sage-500 inline-block animate-ping mr-2" />
              )}
              {events.length === 0 ? 'Awaiting events from optimizer...' : 'No events match current filter.'}
            </div>
          ) : (
            filteredEvents.map((ev, idx) => {
              const eventName = (ev.event_type || ev.category || '').toLowerCase();
              const isAccepted = eventName.includes('accepted');
              const isRejected = eventName.includes('rejected');
              const isStepBack = eventName.includes('step_back') || eventName.includes('rollback');
              const isInterrupted = eventName.includes('interrupted') || eventName.includes('failed');

              let displayTime = '';
              if (ev.timestamp) {
                try {
                  displayTime = new Date(ev.timestamp).toLocaleTimeString();
                } catch {
                  displayTime = '';
                }
              }

              return (
                <div
                  key={ev.event_id || idx}
                  className={`p-2.5 rounded-lg border flex items-start gap-3 ${
                    isAccepted
                      ? 'bg-emerald-50/80 border-emerald-200 text-emerald-900'
                      : isRejected
                      ? 'bg-stone-100 border-stone-200 text-stone-700'
                      : isStepBack
                      ? 'bg-amber-50/80 border-amber-200 text-amber-900'
                      : isInterrupted
                      ? 'bg-rose-100 border-rose-300 text-rose-900'
                      : 'bg-white border-surface-border text-stone-800'
                  }`}
                >
                  <div className="flex-shrink-0 mt-0.5">
                    {isAccepted && <CheckCircle2 className="w-4 h-4 text-emerald-600" />}
                    {isRejected && <XCircle className="w-4 h-4 text-stone-400" />}
                    {isStepBack && <RotateCcw className="w-4 h-4 text-amber-600" />}
                    {isInterrupted && <AlertTriangle className="w-4 h-4 text-rose-600" />}
                    {!isAccepted && !isRejected && !isStepBack && !isInterrupted && (
                      <span className="w-2 h-2 rounded-full bg-sage-600 inline-block m-1" />
                    )}
                  </div>
                  <div className="flex-1 overflow-x-auto">
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-[11px] uppercase tracking-wider text-sage-800">
                        [{ev.phase || 'info'}]
                      </span>
                      <span className="font-semibold">{ev.event_type || ev.category || 'event'}</span>
                      {displayTime && (
                        <span className="text-[10px] text-stone-400 ml-auto">
                          {displayTime}
                        </span>
                      )}
                    </div>
                    {ev.payload && Object.keys(ev.payload).length > 0 && (
                      <div className="mt-1 space-y-1 text-[11px] text-stone-600">
                        <p className="break-words">{summarizePayload(ev.payload)}</p>
                        <details className="text-[10px] text-stone-500">
                          <summary className="cursor-pointer select-none hover:text-stone-800">Raw JSON</summary>
                          <pre className="mt-1 overflow-x-auto rounded bg-surface-100 p-2 font-mono text-[10px]">
                            {JSON.stringify(ev.payload, null, 2)}
                          </pre>
                        </details>
                      </div>
                    )}
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
};
