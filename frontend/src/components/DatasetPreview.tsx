import { useEffect, useRef, useState } from 'react';
import {
  inspectDataset,
  previewDataset,
  previewDatasetTemplate,
  runBaselineSanityCheck,
  validateDataset,
} from '../services/api';
import {
  BaselineSanityResponse,
  DatasetInput,
  DatasetInspectResult,
  DatasetPreviewSample,
  DatasetValidationResult,
} from '../types';

interface DatasetPreviewProps {
  input: DatasetInput;
  modelId?: string;
  device?: string;
  onValidationChange: (valid: boolean) => void;
}

export function DatasetPreview({ input, modelId, device, onValidationChange }: DatasetPreviewProps) {
  const request = useRef<AbortController | null>(null);
  const [inspection, setInspection] = useState<DatasetInspectResult | null>(null);
  const [samples, setSamples] = useState<DatasetPreviewSample[]>([]);
  const [validation, setValidation] = useState<DatasetValidationResult | null>(null);
  const [promptTemplate, setPromptTemplate] = useState<string>('');
  const [templatePreviewing, setTemplatePreviewing] = useState(false);
  const [sanityLoading, setSanityLoading] = useState(false);
  const [sanityResult, setSanityResult] = useState<BaselineSanityResponse | null>(null);
  const [sanityError, setSanityError] = useState<string | null>(null);
  const [validating, setValidating] = useState(false);
  const [validationError, setValidationError] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => () => request.current?.abort(), []);

  async function loadPreview() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setInspection(null);
    setValidation(null);
    setValidationError(null);
    setSanityResult(null);
    setSanityError(null);
    onValidationChange(false);
    setSamples([]);
    setError(null);
    setValidating(false);
    setLoading(true);

    const [report, preview] = await Promise.allSettled([
      inspectDataset(input, controller.signal),
      promptTemplate.trim()
        ? previewDatasetTemplate({ ...input, prompt_template: promptTemplate.trim(), limit: 3 }, controller.signal).then(
            (res) => res.samples
          )
        : previewDataset(input, controller.signal),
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

  async function handleTemplatePreview() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setTemplatePreviewing(true);
    setError(null);
    try {
      const res = await previewDatasetTemplate(
        { ...input, prompt_template: promptTemplate.trim() || undefined, limit: 3 },
        controller.signal
      );
      if (!controller.signal.aborted) setSamples(res.samples);
    } catch (failure) {
      if (!controller.signal.aborted) {
        setError(failure instanceof Error ? failure.message : String(failure));
      }
    } finally {
      if (!controller.signal.aborted) setTemplatePreviewing(false);
    }
  }

  async function handleSanityCheck() {
    if (!modelId?.trim()) return;
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setSanityLoading(true);
    setSanityError(null);
    setSanityResult(null);
    try {
      const res = await runBaselineSanityCheck(
        {
          ...input,
          model_id: modelId.trim(),
          prompt_template: promptTemplate.trim() || undefined,
          scorer: validation?.summary.recommended_scorer || undefined,
          device: device || 'auto',
          sample_limit: 5,
        },
        controller.signal
      );
      if (!controller.signal.aborted) setSanityResult(res);
    } catch (failure) {
      if (!controller.signal.aborted) {
        setSanityError(failure instanceof Error ? failure.message : String(failure));
      }
    } finally {
      if (!controller.signal.aborted) setSanityLoading(false);
    }
  }

  async function runValidation() {
    request.current?.abort();
    const controller = new AbortController();
    request.current = controller;
    setValidationError(null);
    setValidation(null);
    setLoading(false);
    setValidating(true);
    onValidationChange(false);
    try {
      const result = await validateDataset(input, controller.signal);
      if (controller.signal.aborted) return;
      setValidation(result);
      onValidationChange(result.valid);
    } catch (failure) {
      if (!controller.signal.aborted) {
        setValidationError(failure instanceof Error ? failure.message : String(failure));
      }
    } finally {
      if (!controller.signal.aborted) setValidating(false);
    }
  }

  return (
    <div className="space-y-3 border-t border-surface-border pt-3 text-xs">
      {/* Optional Prompt Template Mapping */}
      <div className="space-y-1.5">
        <label className="block font-medium text-stone-700">
          Prompt Template Override (Optional)
        </label>
        <div className="flex flex-wrap gap-2">
          <input
            type="text"
            value={promptTemplate}
            onChange={(e) => setPromptTemplate(e.target.value)}
            placeholder="e.g. Question: {input}\nAnswer:"
            className="flex-1 min-w-[200px] rounded-lg border border-surface-border bg-white px-2.5 py-1.5 font-mono text-xs"
          />
          <button
            type="button"
            onClick={handleTemplatePreview}
            disabled={templatePreviewing || loading || validating}
            className="rounded-lg border border-surface-border bg-white px-3 py-1.5 font-semibold text-stone-700 disabled:opacity-60"
          >
            {templatePreviewing ? 'Rendering…' : 'Preview template'}
          </button>
        </div>
        <p className="text-[11px] text-stone-500">
          Supports literal <code className="font-mono">{'{input}'}</code> and{' '}
          <code className="font-mono">{'{target}'}</code> placeholders.
        </p>
      </div>

      <div className="flex flex-wrap items-center gap-2">
        <button
          type="button"
          onClick={loadPreview}
          disabled={loading || validating || sanityLoading}
          className="rounded-lg border border-surface-border bg-white px-3 py-2 font-semibold text-stone-700 disabled:opacity-60"
        >
          {loading ? 'Inspecting dataset…' : 'Inspect and preview dataset'}
        </button>
        {modelId?.trim() && (
          <button
            type="button"
            onClick={handleSanityCheck}
            disabled={sanityLoading || loading || validating}
            className="rounded-lg border border-sage-300 bg-sage-50 px-3 py-2 font-semibold text-sage-900 disabled:opacity-60"
          >
            {sanityLoading ? 'Running 5-sample check…' : '5-Sample Baseline Sanity Check'}
          </button>
        )}
      </div>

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
      {inspection && (
        <button
          type="button"
          onClick={runValidation}
          disabled={loading || validating || sanityLoading}
          className="rounded-lg bg-sage-700 px-3 py-2 font-semibold text-white disabled:opacity-60"
        >
          {validating ? 'Validating dataset…' : 'Validate dataset'}
        </button>
      )}
      {validationError && <p role="alert" className="text-rose-800">{validationError}</p>}
      {validation && (
        <div role="status" className="space-y-1 rounded-lg border border-surface-border bg-white p-3">
          <h3 className="font-semibold">{validation.valid ? 'Dataset ready' : 'Dataset needs changes'}</h3>
          {validation.valid && <p>Recommended scorer: {validation.summary.recommended_scorer}</p>}
          {Object.entries(validation.summary.partition_counts).length > 0 && (
            <p>{Object.entries(validation.summary.partition_counts).map(([split, total]) => `${split}: ${total}`).join(' · ')}</p>
          )}
          {validation.errors.length > 0 && (
            <ul className="list-disc pl-4 text-rose-800">
              {validation.errors.map((item, index) => <li key={index}>{item}</li>)}
            </ul>
          )}
          {validation.warnings.length > 0 && (
            <ul className="list-disc pl-4 text-amber-900">
              {validation.warnings.map((item, index) => <li key={index}>{item}</li>)}
            </ul>
          )}
        </div>
      )}

      {sanityError && <p role="alert" className="text-rose-800">{sanityError}</p>}
      {sanityResult && (
        <div role="status" className="space-y-2 rounded-lg border border-surface-border bg-white p-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="font-semibold text-stone-900">
              Baseline Sanity Check: {sanityResult.correct_count}/{sanityResult.samples_checked} matched (
              {(sanityResult.accuracy * 100).toFixed(0)}%)
            </h3>
            <span className="font-mono text-[11px] text-stone-500">scorer: {sanityResult.scorer}</span>
          </div>
          {sanityResult.all_zero_warning && sanityResult.warning && (
            <p className="rounded-lg border border-amber-200 bg-amber-50 p-2 text-amber-900">
              {sanityResult.warning}
            </p>
          )}
          <div className="space-y-1.5">
            {sanityResult.results.map((row) => (
              <div key={row.id} className="rounded border border-surface-border bg-surface-50 p-2 space-y-0.5">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-mono text-[11px] text-stone-600">#{row.id} · {row.scorer_note}</span>
                  <span
                    className={`rounded px-1.5 py-0.5 text-[10px] font-bold ${
                      row.matched ? 'bg-emerald-100 text-emerald-800' : 'bg-rose-100 text-rose-800'
                    }`}
                  >
                    {row.matched ? 'PASS' : 'MISS'}
                  </span>
                </div>
                <p><span className="font-semibold">Expected:</span> {row.expected}</p>
                <p className="break-words">
                  <span className="font-semibold">Predicted:</span>{' '}
                  {row.error ? <span className="text-rose-700">{row.error}</span> : row.predicted || '(empty)'}
                </p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
