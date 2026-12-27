export const RUN_PHASES = [
  'Preflight',
  'Load',
  'Baseline',
  'Screen',
  'Validate',
  'Export',
  'Verify',
] as const;

export function derivePhaseIndex(
  events: Array<{ phase?: string; event_type?: string; category?: string }>,
  status?: string
): number {
  if (status === 'completed') return RUN_PHASES.length - 1;
  for (let i = events.length - 1; i >= 0; i--) {
    const raw = `${events[i].phase || ''} ${events[i].event_type || ''} ${events[i].category || ''}`.toLowerCase();
    if (raw.includes('verify') || raw.includes('reload') || raw.includes('run_completed')) return 6;
    if (raw.includes('export') || raw.includes('save')) return 5;
    if (raw.includes('validat') || raw.includes('accept') || raw.includes('reject')) return 4;
    if (raw.includes('screen') || raw.includes('search') || raw.includes('prun') || raw.includes('candidate')) return 3;
    if (raw.includes('baseline')) return 2;
    if (raw.includes('load') || raw.includes('model')) return 1;
    if (raw.includes('preflight') || raw.includes('init')) return 0;
  }
  return status === 'running' ? 1 : 0;
}

export function formatElapsedSeconds(totalSec: number): string {
  const safe = Math.max(0, Math.floor(totalSec));
  const hrs = Math.floor(safe / 3600);
  const mins = Math.floor((safe % 3600) / 60);
  const secs = safe % 60;
  if (hrs > 0) return `${hrs}h ${mins}m ${secs}s`;
  if (mins > 0) return `${mins}m ${secs}s`;
  return `${secs}s`;
}
