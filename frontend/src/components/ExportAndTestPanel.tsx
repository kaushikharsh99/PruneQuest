import React, { useEffect, useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  Copy,
  Package,
  Play,
  Terminal,
} from 'lucide-react';
import {
  ExportOptionsResponse,
  PromptTestResponse,
  QuantExportMethodId,
  QuantizeExportResponse,
} from '../types';
import {
  cancelExportTask,
  fetchExportOptions,
  fetchExportTaskStatus,
  startAsyncPromptTest,
  startAsyncQuantizeExport,
} from '../services/api';

interface ExportAndTestPanelProps {
  runId: string;
  modelId: string;
  initialTab?: 'export' | 'prompt';
  initialOptions?: ExportOptionsResponse | null;
}

const SNIPPET_LABELS: Record<string, string> = {
  ollama_modelfile: 'Ollama Modelfile',
  ollama_command: 'Ollama Run Command',
  llama_cpp_command: 'llama.cpp CLI Command',
  vllm_command: 'vLLM Serve Command',
};

export const ExportAndTestPanel: React.FC<ExportAndTestPanelProps> = ({
  runId,
  modelId,
  initialTab = 'export',
  initialOptions = null,
}) => {
  const [activeTab, setActiveTab] = useState<'export' | 'prompt'>(initialTab);
  const [options, setOptions] = useState<ExportOptionsResponse | null>(initialOptions);
  const [loadingOptions, setLoadingOptions] = useState<boolean>(!initialOptions);
  const [optionsError, setOptionsError] = useState<string | null>(null);

  // Quantize & export state
  const [method, setMethod] = useState<QuantExportMethodId>('gguf');
  const [ggufOuttype, setGgufOuttype] = useState<string>('q8_0');
  const [computeDtype, setComputeDtype] = useState<'bfloat16' | 'float16' | 'float32'>('bfloat16');
  const [bits, setBits] = useState<number>(4);
  const [groupSize, setGroupSize] = useState<number>(128);
  const [calibrationDataset, setCalibrationDataset] = useState<string>('');
  const [exporting, setExporting] = useState<boolean>(false);
  const [exportTaskId, setExportTaskId] = useState<string | null>(null);
  const [exportProgress, setExportProgress] = useState<string>('');
  const [exportError, setExportError] = useState<string | null>(null);
  const [latestExport, setLatestExport] = useState<QuantizeExportResponse | null>(null);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);

  // Prompt test state
  const [prompt, setPrompt] = useState<string>('Explain structured neural network pruning in two sentences.');
  const [maxNewTokens, setMaxNewTokens] = useState<number>(64);
  const [temperature, setTemperature] = useState<number>(0);
  const [includeBaseline, setIncludeBaseline] = useState<boolean>(true);
  const [testingPrompt, setTestingPrompt] = useState<boolean>(false);
  const [promptTaskId, setPromptTaskId] = useState<string | null>(null);
  const [promptProgress, setPromptProgress] = useState<string>('');
  const [promptError, setPromptError] = useState<string | null>(null);
  const [promptResult, setPromptResult] = useState<PromptTestResponse | null>(null);
  const mountedRef = React.useRef<boolean>(true);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
    };
  }, []);

  useEffect(() => {
    if (initialOptions) return;
    const controller = new AbortController();
    setLoadingOptions(true);
    setOptionsError(null);
    fetchExportOptions(runId, controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setOptions(data);
          const firstAvailable = data.methods.find((m) => m.available);
          if (firstAvailable) {
            setMethod(firstAvailable.id);
          }
        }
      })
      .catch((err) => {
        if (!controller.signal.aborted) setOptionsError(err.message);
      })
      .finally(() => {
        if (!controller.signal.aborted) setLoadingOptions(false);
      });
    return () => controller.abort();
  }, [runId, initialOptions]);

  const selectedMethodInfo = options?.methods.find((m) => m.id === method);

  const handleCopy = (key: string, value: string) => {
    if (!navigator.clipboard?.writeText) return;
    navigator.clipboard.writeText(value).then(() => {
      setCopiedKey(key);
      setTimeout(() => setCopiedKey(null), 1800);
    }).catch(() => {});
  };

  const pollTask = async <T,>(
    taskId: string,
    onProgress: (msg: string) => void
  ): Promise<T | null> => {
    while (mountedRef.current) {
      await new Promise((resolve) => setTimeout(resolve, 600));
      if (!mountedRef.current) return null;
      const status = await fetchExportTaskStatus<T>(runId, taskId);
      onProgress(status.progress_message || status.status);
      if (status.status === 'completed') {
        return status.result ?? null;
      }
      if (status.status === 'cancelled') {
        return null;
      }
      if (status.status === 'failed') {
        throw new Error(status.error || 'Background task failed.');
      }
    }
    return null;
  };

  const handleExport = async () => {
    setExporting(true);
    setExportError(null);
    setLatestExport(null);
    setExportProgress('Starting export…');
    try {
      const task = await startAsyncQuantizeExport(runId, {
        method,
        bits,
        group_size: groupSize,
        compute_dtype: computeDtype,
        gguf_outtype: ggufOuttype,
        calibration_dataset: calibrationDataset.trim() || undefined,
        verify_smoke: true,
      });
      setExportTaskId(task.task_id);
      setExportProgress(task.progress_message);
      const res = await pollTask<QuantizeExportResponse>(task.task_id, (msg) => {
        if (mountedRef.current) setExportProgress(msg);
      });
      if (res && mountedRef.current) {
        setLatestExport(res);
        const refreshed = await fetchExportOptions(runId).catch(() => null);
        if (refreshed && mountedRef.current) setOptions(refreshed);
      }
    } catch (err: any) {
      if (mountedRef.current) setExportError(err.message || 'Quantized export failed.');
    } finally {
      if (mountedRef.current) {
        setExporting(false);
        setExportTaskId(null);
        setExportProgress('');
      }
    }
  };

  const handleRunPrompt = async () => {
    setTestingPrompt(true);
    setPromptError(null);
    setPromptProgress('Starting prompt check…');
    try {
      const task = await startAsyncPromptTest(runId, {
        prompt: prompt.trim(),
        max_new_tokens: maxNewTokens,
        temperature,
        include_baseline: includeBaseline,
      });
      setPromptTaskId(task.task_id);
      setPromptProgress(task.progress_message);
      const res = await pollTask<PromptTestResponse>(task.task_id, (msg) => {
        if (mountedRef.current) setPromptProgress(msg);
      });
      if (res && mountedRef.current) setPromptResult(res);
    } catch (err: any) {
      if (mountedRef.current) setPromptError(err.message || 'Prompt test failed.');
    } finally {
      if (mountedRef.current) {
        setTestingPrompt(false);
        setPromptTaskId(null);
        setPromptProgress('');
      }
    }
  };

  const handleCancelTask = async (taskId: string | null) => {
    if (!taskId) return;
    await cancelExportTask(runId, taskId).catch(() => {});
  };

  const renderSnippets = (prefix: string, snippets?: Record<string, string>) => {
    if (!snippets || Object.keys(snippets).length === 0) return null;
    return (
      <div className="space-y-2.5 pt-2">
        {Object.entries(snippets).map(([key, content]) => (
          <div key={key} className="space-y-1">
            <div className="flex items-center justify-between">
              <span className="text-[11px] font-semibold text-stone-700 inline-flex items-center gap-1">
                <Terminal className="w-3 h-3 text-sage-700" />
                {SNIPPET_LABELS[key] || key}
              </span>
              <button
                type="button"
                onClick={() => handleCopy(`${prefix}-${key}`, content)}
                className="text-[11px] text-sage-700 hover:text-sage-900 font-semibold inline-flex items-center gap-1"
              >
                <Copy className="w-3 h-3" />
                <span>{copiedKey === `${prefix}-${key}` ? 'Copied' : 'Copy'}</span>
              </button>
            </div>
            <pre className="bg-stone-900 text-stone-100 p-3 rounded-xl text-[11px] font-mono overflow-x-auto whitespace-pre-wrap break-all">
              {content}
            </pre>
          </div>
        ))}
      </div>
    );
  };

  return (
    <div className="bg-white border border-surface-border rounded-2xl p-6 shadow-sm space-y-5">
      <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-bold text-stone-900">Export &amp; Runtime Prompt Test</h2>
          <p className="text-xs text-stone-500">
            Convert the pruned checkpoint to GGUF / quantized formats or smoke-test prompts side by side against {modelId}.
          </p>
        </div>
        <div className="inline-flex bg-surface-100 border border-surface-border rounded-xl p-1 gap-1 self-start sm:self-auto">
          <button
            type="button"
            onClick={() => setActiveTab('export')}
            className={`inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg transition-colors ${
              activeTab === 'export'
                ? 'bg-white text-sage-800 shadow-sm border border-surface-border'
                : 'text-stone-600 hover:text-stone-900'
            }`}
          >
            <Package className="w-3.5 h-3.5" />
            <span>Quantize &amp; Export</span>
          </button>
          <button
            type="button"
            onClick={() => setActiveTab('prompt')}
            className={`inline-flex items-center gap-1.5 text-xs font-semibold px-3 py-1.5 rounded-lg transition-colors ${
              activeTab === 'prompt'
                ? 'bg-white text-sage-800 shadow-sm border border-surface-border'
                : 'text-stone-600 hover:text-stone-900'
            }`}
          >
            <Play className="w-3.5 h-3.5" />
            <span>Prompt Test</span>
          </button>
        </div>
      </div>

      {loadingOptions && (
        <p className="text-xs text-stone-500">Checking installed quantization backends…</p>
      )}
      {optionsError && (
        <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center gap-2">
          <AlertCircle className="w-4 h-4 shrink-0" />
          <span>{optionsError}</span>
        </div>
      )}

      {!loadingOptions && activeTab === 'export' && options && (
        <div className="space-y-4">
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-2.5">
            {options.methods.map((m) => (
              <button
                key={m.id}
                type="button"
                onClick={() => setMethod(m.id)}
                className={`text-left rounded-xl border p-3 transition-colors ${
                  method === m.id
                    ? 'border-sage-600 bg-sage-50/70'
                    : 'border-surface-border bg-surface-50 hover:bg-surface-100'
                }`}
              >
                <div className="text-xs font-bold text-stone-900">{m.label}</div>
                <span
                  className={`inline-block mt-1.5 text-[10px] font-semibold px-2 py-0.5 rounded-full ${
                    m.available
                      ? 'bg-emerald-50 text-emerald-700 border border-emerald-200'
                      : 'bg-amber-50 text-amber-800 border border-amber-200'
                  }`}
                >
                  {m.available ? 'Ready' : 'Dep missing'}
                </span>
              </button>
            ))}
          </div>

          {selectedMethodInfo && (
            <div className="bg-surface-50 border border-surface-border rounded-xl p-4 space-y-3">
              <div className="text-xs text-stone-600">
                <span className="font-semibold text-stone-800">{selectedMethodInfo.label}:</span>{' '}
                {selectedMethodInfo.requirement_hint}
              </div>

              <div className="grid grid-cols-1 sm:grid-cols-3 gap-3">
                {selectedMethodInfo.supports_gguf_outtype && (
                  <label className="text-xs text-stone-700 space-y-1 block">
                    <span className="font-semibold">GGUF Output Type</span>
                    <select
                      value={ggufOuttype}
                      onChange={(e) => setGgufOuttype(e.target.value)}
                      className="w-full rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
                    >
                      {(options.gguf_outtypes || ['q8_0', 'f16', 'bf16', 'f32']).map((ot) => (
                        <option key={ot} value={ot}>
                          {ot}
                        </option>
                      ))}
                    </select>
                  </label>
                )}

                {method === 'bnb-4bit' && (
                  <label className="text-xs text-stone-700 space-y-1 block">
                    <span className="font-semibold">Compute Dtype</span>
                    <select
                      value={computeDtype}
                      onChange={(e) => setComputeDtype(e.target.value as 'bfloat16' | 'float16' | 'float32')}
                      className="w-full rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
                    >
                      <option value="bfloat16">bfloat16</option>
                      <option value="float16">float16</option>
                      <option value="float32">float32</option>
                    </select>
                  </label>
                )}

                {selectedMethodInfo.needs_calibration && (
                  <>
                    <label className="text-xs text-stone-700 space-y-1 block">
                      <span className="font-semibold">Bits</span>
                      <input
                        type="number"
                        min={4}
                        max={8}
                        value={bits}
                        onChange={(e) => setBits(Number(e.target.value))}
                        className="w-full rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
                      />
                    </label>
                    <label className="text-xs text-stone-700 space-y-1 block">
                      <span className="font-semibold">Group Size</span>
                      <input
                        type="number"
                        min={16}
                        step={16}
                        value={groupSize}
                        onChange={(e) => setGroupSize(Number(e.target.value))}
                        className="w-full rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
                      />
                    </label>
                    <label className="text-xs text-stone-700 space-y-1 block sm:col-span-3">
                      <span className="font-semibold">Calibration Dataset</span>
                      <input
                        type="text"
                        placeholder="e.g. wikitext2 or c4"
                        value={calibrationDataset}
                        onChange={(e) => setCalibrationDataset(e.target.value)}
                        className="w-full rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
                      />
                    </label>
                  </>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-3 pt-1">
                <button
                  type="button"
                  disabled={exporting || !options.checkpoint_available || !selectedMethodInfo.available}
                  onClick={handleExport}
                  className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-4 py-2 rounded-xl disabled:opacity-40"
                >
                  <Package className="w-3.5 h-3.5" />
                  <span>{exporting ? (exportProgress || 'Exporting…') : `Export as ${selectedMethodInfo.label}`}</span>
                </button>
                {exporting && exportTaskId && (
                  <button
                    type="button"
                    onClick={() => handleCancelTask(exportTaskId)}
                    className="inline-flex items-center gap-1 bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 text-xs font-semibold px-3 py-2 rounded-xl"
                  >
                    Cancel Export
                  </button>
                )}
                {!options.checkpoint_available && (
                  <span className="text-xs text-stone-500">No saved checkpoint found on disk for this run.</span>
                )}
              </div>
            </div>
          )}

          {exportError && (
            <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{exportError}</span>
            </div>
          )}

          {latestExport && (
            <div className="bg-emerald-50/70 border border-emerald-200 rounded-xl p-4 space-y-2">
              <div className="flex items-center gap-1.5 text-xs font-bold text-emerald-900">
                <CheckCircle2 className="w-4 h-4 text-emerald-600" />
                <span>Exported {latestExport.method.toUpperCase()} artifact</span>
              </div>
              <p className="text-xs font-mono text-stone-700 break-all">{latestExport.output_path}</p>
              <p className="text-[11px] text-emerald-800">
                Smoke check: {latestExport.smoke_passed ? 'Passed' : 'Not verified'} — {latestExport.smoke_message}
              </p>
              {renderSnippets('latest', latestExport.snippets)}
            </div>
          )}

          {options.existing_exports.length > 0 && (
            <div className="space-y-3 pt-1">
              <h3 className="text-xs font-bold text-stone-800">Saved Quantized Exports</h3>
              {options.existing_exports.map((exp, idx) => (
                <div key={`${exp.output_path}-${idx}`} className="border border-surface-border rounded-xl p-4 space-y-2">
                  <div className="flex flex-wrap items-center justify-between gap-2">
                    <span className="text-xs font-bold text-stone-900 uppercase">{exp.method}</span>
                    <span className="text-[11px] text-stone-500 font-mono">
                      {exp.gguf_outtype || (exp.bits ? `${exp.bits}-bit` : 'default')}
                    </span>
                  </div>
                  <p className="text-xs font-mono text-stone-600 break-all">{exp.output_path}</p>
                  {renderSnippets(`saved-${idx}`, exp.snippets)}
                </div>
              ))}
            </div>
          )}

          {options.checkpoint_snippets && Object.keys(options.checkpoint_snippets).length > 0 && (
            <div className="border-t border-surface-border pt-3">
              <h3 className="text-xs font-bold text-stone-800 mb-1">Serve Full Pruned Checkpoint</h3>
              {renderSnippets('ckpt', options.checkpoint_snippets)}
            </div>
          )}
        </div>
      )}

      {!loadingOptions && activeTab === 'prompt' && (
        <div className="space-y-4">
          <div className="space-y-2">
            <label className="text-xs font-semibold text-stone-700 block">Prompt</label>
            <textarea
              rows={3}
              value={prompt}
              onChange={(e) => setPrompt(e.target.value)}
              placeholder="Enter a prompt to compare baseline and pruned model outputs..."
              className="w-full rounded-xl border border-surface-border bg-surface-50 px-3 py-2 text-xs text-stone-900 focus:outline-none focus:ring-2 focus:ring-sage-500/30"
            />
          </div>

          <div className="flex flex-wrap items-end gap-4">
            <label className="text-xs text-stone-700 space-y-1">
              <span className="font-semibold block">Max New Tokens</span>
              <input
                type="number"
                min={1}
                max={512}
                value={maxNewTokens}
                onChange={(e) => setMaxNewTokens(Number(e.target.value))}
                className="w-24 rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
              />
            </label>
            <label className="text-xs text-stone-700 space-y-1">
              <span className="font-semibold block">Temperature</span>
              <input
                type="number"
                min={0}
                max={2}
                step={0.1}
                value={temperature}
                onChange={(e) => setTemperature(Number(e.target.value))}
                className="w-24 rounded-lg border border-surface-border bg-white px-2.5 py-1.5 text-xs font-mono"
              />
            </label>
            <label className="inline-flex items-center gap-2 text-xs text-stone-700 pb-1.5 cursor-pointer">
              <input
                type="checkbox"
                checked={includeBaseline}
                onChange={(e) => setIncludeBaseline(e.target.checked)}
                className="rounded border-surface-border text-sage-700"
              />
              <span>Compare against baseline</span>
            </label>
            <div className="flex items-center gap-2 ml-auto">
              {testingPrompt && promptTaskId && (
                <button
                  type="button"
                  onClick={() => handleCancelTask(promptTaskId)}
                  className="inline-flex items-center gap-1 bg-white hover:bg-rose-50 text-rose-700 border border-rose-200 text-xs font-semibold px-3 py-2 rounded-xl"
                >
                  Cancel
                </button>
              )}
              <button
                type="button"
                disabled={testingPrompt || !prompt.trim() || !options?.checkpoint_available}
                onClick={handleRunPrompt}
                className="inline-flex items-center gap-1.5 bg-sage-700 hover:bg-sage-800 text-white text-xs font-semibold px-4 py-2 rounded-xl disabled:opacity-40"
              >
                <Play className="w-3.5 h-3.5" />
                <span>{testingPrompt ? (promptProgress || 'Generating…') : 'Run Prompt Check'}</span>
              </button>
            </div>
          </div>

          {promptError && (
            <div className="bg-rose-50 border border-rose-200 rounded-xl p-3 text-xs text-rose-800 flex items-center gap-2">
              <AlertCircle className="w-4 h-4 shrink-0" />
              <span>{promptError}</span>
            </div>
          )}

          {promptResult && (
            <div className={`grid grid-cols-1 ${promptResult.baseline ? 'md:grid-cols-2' : ''} gap-4`}>
              {promptResult.baseline && (
                <div className="border border-surface-border rounded-xl p-4 bg-surface-50 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-xs font-bold text-stone-800">Baseline</span>
                    {!promptResult.baseline.error && (
                      <span className="text-[11px] font-mono text-stone-500">
                        {promptResult.baseline.latency_ms.toFixed(0)} ms · {promptResult.baseline.tokens_generated} tok ·{' '}
                        {promptResult.baseline.tokens_per_sec.toFixed(1)} tok/s
                      </span>
                    )}
                  </div>
                  {promptResult.baseline.error ? (
                    <p className="text-xs text-rose-700">{promptResult.baseline.error}</p>
                  ) : (
                    <pre className="text-xs text-stone-800 whitespace-pre-wrap font-mono leading-relaxed">
                      {promptResult.baseline.output_text || '(empty output)'}
                    </pre>
                  )}
                </div>
              )}

              <div className="border border-sage-200 rounded-xl p-4 bg-sage-50/40 space-y-2">
                <div className="flex items-center justify-between gap-2">
                  <span className="text-xs font-bold text-sage-900">Pruned Checkpoint</span>
                  {!promptResult.pruned.error && (
                    <span className="text-[11px] font-mono text-sage-700">
                      {promptResult.pruned.latency_ms.toFixed(0)} ms · {promptResult.pruned.tokens_generated} tok ·{' '}
                      {promptResult.pruned.tokens_per_sec.toFixed(1)} tok/s
                    </span>
                  )}
                </div>
                {promptResult.pruned.error ? (
                  <p className="text-xs text-rose-700">{promptResult.pruned.error}</p>
                ) : (
                  <pre className="text-xs text-stone-900 whitespace-pre-wrap font-mono leading-relaxed">
                    {promptResult.pruned.output_text || '(empty output)'}
                  </pre>
                )}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
