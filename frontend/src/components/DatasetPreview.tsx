import { useEffect, useRef, useState } from 'react';
import { inspectDataset, previewDataset } from '../services/api';
import { DatasetInput, DatasetInspectResult, DatasetPreviewSample } from '../types';

export function DatasetPreview({ input }: { input: DatasetInput }) {
  const request = useRef<AbortController | null>(null);
  const [inspection, setInspection] = useState<DatasetInspectResult | null>(null);
  const [samples, setSamples] = useState<DatasetPreviewSample[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => () => request.current?.abort(), []);

  async function loadPreview() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setInspection(null);
    setSamples([]);
    setError(null);
    setLoading(true);

    const [report, preview] = await Promise.allSettled([
      inspectDataset(input, controller.signal),
      previewDataset(input, controller.signal),
    ]);

    if (controller.signal.aborted) return;
    if (report.status === 'fulfilled') setInspection(report.value);
    if (preview.status === 'fulfilled') setSamples(preview.value);
    const failures = [report, preview].filter((result) => result.status === 'rejected');
    if (failures.length) {
      setError([...new Set(failures.map((result) => String(result.reason?.message ?? result.reason)))].join(' '));
    }
    setLoading(false);
  }

  return (
    <div className="space-y-3 border-t border-surface-border pt-3 text-xs">
      <button type="button" onClick={loadPreview} disabled={loading}
        className="rounded-lg border border-surface-border bg-white px-3 py-2 font-semibold text-stone-700 disabled:opacity-60">
        {loading ? 'Inspecting dataset…' : 'Inspect and preview dataset'}
      </button>
      {error && <p role="alert" className="text-rose-800">{error}</p>}
      {inspection && (
        <div className="space-y-1 rounded-lg border border-surface-border bg-white p-3">
          <h3 className="font-semibold text-stone-900">Dataset inspection</h3>
          <p>Task: {inspection.detected_task} · Source: {inspection.source_type}</p>
          <p>Columns: {inspection.schema_info.columns.join(', ') || 'Unavailable'}</p>
          <p>Input: {inspection.field_mapping.input_column ?? 'Unavailable'} · Target: {inspection.field_mapping.target_column ?? 'Unavailable'}</p>
          {inspection.warnings.length > 0 && (
            <ul className="list-disc space-y-1 pl-4 text-amber-900">
              {inspection.warnings.map((warning) => <li key={warning}>{warning}</li>)}
            </ul>
          )}
        </div>
      )}
      {samples.length > 0 && (
        <div className="space-y-2">
          <h3 className="font-semibold text-stone-900">Sample prompts and targets</h3>
          {samples.map((sample, index) => (
            <dl key={`${sample.id}-${index}`} className="space-y-1 rounded-lg border border-surface-border bg-white p-3">
              <dt className="font-semibold">Prompt</dt>
              <dd className="whitespace-pre-wrap break-words">{sample.rendered_prompt}</dd>
              <dt className="font-semibold">Expected target</dt>
              <dd className="whitespace-pre-wrap break-words">{sample.target}</dd>
            </dl>
          ))}
        </div>
      )}
      {inspection && !samples.length && !error && <p>No sample prompts were returned.</p>}
    </div>
  );
}
