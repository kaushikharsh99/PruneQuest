import {
  ActiveOptimization,
  SystemInfo,
  SystemDiagnosticsResponse,
  ModelInspectResult,
  BenchmarkInfo,
  DatasetInspectResult,
  DatasetInput,
  DatasetPreviewSample,
  DatasetValidationResult,
  PreflightResponse,
  StartOptimizationRequest,
  RunSummaryItem,
  RunDetailItem,
  RunArtifactsResponse,
  FrontierCheckpoint,
  ExportOptionsResponse,
  QuantizeExportRequest,
  QuantizeExportResponse,
  PromptTestRequest,
  PromptTestResponse,
  PruningRecipe,
  ModelSessionStatus,
  ChatMessage,
  ChatPresetPrompt,
  ChatSlotResult,
  ChatVoteWinner,
  ChatVotesResponse,
  ChatVoteTally,
  ServingApiKeyRecord,
  UploadedDatasetFile,
  BaselineSanityResponse,
  HubModelSearchItem,
  LocalCacheSummary,
  RunsPageResponse,
  BulkDeleteResponse,
} from '../types';

const BASE_URL = '/api/v1';

export async function fetchSystemInfo(): Promise<SystemInfo> {
  const res = await fetch(`${BASE_URL}/system`);
  if (!res.ok) throw new Error('Failed to fetch system hardware information');
  return res.json();
}

export async function fetchSystemDiagnostics(
  params?: { checkUpdates?: boolean; checkHf?: boolean },
  signal?: AbortSignal
): Promise<SystemDiagnosticsResponse> {
  const q = new URLSearchParams();
  if (params?.checkUpdates) q.set('check_updates', 'true');
  if (params?.checkHf) q.set('check_hf', 'true');
  const res = await fetch(`${BASE_URL}/system/diagnostics?${q.toString()}`, { signal });
  if (!res.ok) throw new Error('Failed to fetch environment diagnostics');
  return res.json();
}

export async function fetchPopularModels(): Promise<any[]> {
  const res = await fetch(`${BASE_URL}/models/popular`);
  if (!res.ok) throw new Error('Failed to fetch popular models');
  return res.json();
}

export async function fetchStrategySupport(): Promise<Record<string, string[]>> {
  const res = await fetch(`${BASE_URL}/models/strategy-support`);
  if (!res.ok) throw new Error('Failed to load strategy support');
  return res.json();
}

export async function inspectModel(modelId: string, signal?: AbortSignal, revision?: string): Promise<ModelInspectResult> {
  const res = await fetch(`${BASE_URL}/models/inspect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ model_id: modelId, revision }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to inspect model architecture');
  }
  return res.json();
}

export async function fetchBenchmarks(): Promise<BenchmarkInfo[]> {
  const res = await fetch(`${BASE_URL}/benchmarks`);
  if (!res.ok) throw new Error('Failed to fetch benchmark catalog');
  return res.json();
}

export async function inspectDataset(input: DatasetInput, signal?: AbortSignal): Promise<DatasetInspectResult> {
  const res = await fetch(`${BASE_URL}/datasets/inspect`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(input),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to inspect dataset schema');
  }
  return res.json();
}

export async function previewDataset(input: DatasetInput, signal?: AbortSignal): Promise<DatasetPreviewSample[]> {
  const res = await fetch(`${BASE_URL}/datasets/preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...input, limit: 3 }),
    signal,
  });
  if (!res.ok) throw new Error('Failed to preview dataset samples');
  const data = await res.json();
  return data.samples || [];
}

export async function validateDataset(input: DatasetInput, signal?: AbortSignal): Promise<DatasetValidationResult> {
  const res = await fetch(`${BASE_URL}/datasets/validate`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(input),
    signal,
  });
  if (!res.ok) {
    const error = await res.json().catch(() => ({}));
    throw new Error(error.detail || 'Failed to validate dataset');
  }
  return res.json();
}

export async function runPreflight(params: StartOptimizationRequest, signal?: AbortSignal): Promise<PreflightResponse> {
  const res = await fetch(`${BASE_URL}/optimization/preflight`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Preflight planning failed');
  }
  return res.json();
}

export async function startOptimization(params: StartOptimizationRequest): Promise<{ job_id: string; run_id: string; status: string; message: string }> {
  const res = await fetch(`${BASE_URL}/optimization/start`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(params),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start optimization job');
  }
  return res.json();
}

export async function fetchActiveOptimization(): Promise<ActiveOptimization> {
  const res = await fetch(`${BASE_URL}/optimization/active`);
  if (!res.ok) throw new Error('Failed to check active optimization');
  return res.json();
}

export async function fetchRuns(
  status?: string,
  model?: string,
  signal?: AbortSignal
): Promise<RunSummaryItem[]> {
  const query = new URLSearchParams();

  if (status) query.set('status', status);
  if (model) query.set('model', model);

  const res = await fetch(`${BASE_URL}/runs?${query.toString()}`, {
    signal,
  });

  if (!res.ok) throw new Error('Failed to fetch runs library');

  return res.json();
}

export async function fetchRunDetails(runId: string, signal?: AbortSignal): Promise<RunDetailItem> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}`, { signal });
  if (!res.ok) throw new Error(`Failed to load details for run '${runId}'`);
  return res.json();
}

export async function fetchRunReport(runId: string, signal?: AbortSignal): Promise<{ summary_markdown: string }> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/report`, { signal });
  if (!res.ok) throw new Error('Report not found for this run');
  return res.json();
}

export async function cancelRun(runId: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/cancel`, {
    method: 'POST',
  });
  if (!res.ok) throw new Error('Failed to request cancellation');
}

export async function resumeRun(runId: string): Promise<{ job_id: string; run_id: string }> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/resume`, {
    method: 'POST',
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to resume run');
  }
  return res.json();
}

export async function compareRuns(runA: string, runB: string): Promise<any> {
  const res = await fetch(`${BASE_URL}/runs/compare?run_a=${encodeURIComponent(runA)}&run_b=${encodeURIComponent(runB)}`);
  if (!res.ok) throw new Error('Failed to compare runs');
  return res.json();
}

export async function fetchRunArtifacts(runId: string, signal?: AbortSignal): Promise<RunArtifactsResponse> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/artifacts`, { signal });
  if (!res.ok) throw new Error(`Failed to fetch artifacts for run '${runId}'`);
  return res.json();
}

export async function deleteRun(runId: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || `Failed to delete run '${runId}'`);
  }
}

export async function fetchRunFrontier(runId: string, signal?: AbortSignal): Promise<{ run_id: string; frontier: FrontierCheckpoint[] }> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/frontier`, { signal });
  if (!res.ok) throw new Error('Failed to load Pareto frontier');
  return res.json();
}

export async function exportFrontierCheckpoint(runId: string, iterationId: string): Promise<{ output_dir: string }> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/frontier/export`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ iteration_id: iterationId, validate_checkpoint: true }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to export frontier checkpoint');
  }
  return res.json();
}

export async function fetchExportOptions(runId: string, signal?: AbortSignal): Promise<ExportOptionsResponse> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/export/options`, { signal });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to load export options');
  }
  return res.json();
}

export async function exportQuantizedCheckpoint(
  runId: string,
  payload: QuantizeExportRequest
): Promise<QuantizeExportResponse> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/export/quantize`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Quantized export failed');
  }
  return res.json();
}

export async function runPromptTest(
  runId: string,
  payload: PromptTestRequest
): Promise<PromptTestResponse> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/prompt-test`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Prompt smoke test failed');
  }
  return res.json();
}

export interface BackgroundTaskResponse<T = any> {
  task_id: string;
  run_id: string;
  kind: 'quantize' | 'prompt_test';
  status: 'pending' | 'running' | 'cancelling' | 'completed' | 'failed' | 'cancelled';
  progress_message: string;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  result?: T | null;
  error?: string | null;
}

export async function startAsyncQuantizeExport(
  runId: string,
  payload: QuantizeExportRequest
): Promise<BackgroundTaskResponse<QuantizeExportResponse>> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/export/quantize/async`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start quantized export');
  }
  return res.json();
}

export async function startAsyncPromptTest(
  runId: string,
  payload: PromptTestRequest
): Promise<BackgroundTaskResponse<PromptTestResponse>> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/prompt-test/async`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to start prompt test');
  }
  return res.json();
}

export async function fetchExportTaskStatus<T = any>(
  runId: string,
  taskId: string,
  signal?: AbortSignal
): Promise<BackgroundTaskResponse<T>> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/tasks/${encodeURIComponent(taskId)}`, {
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to check task status');
  }
  return res.json();
}

export async function cancelExportTask(runId: string, taskId: string): Promise<BackgroundTaskResponse> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/tasks/${encodeURIComponent(taskId)}/cancel`, {
    method: 'POST',
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to cancel task');
  }
  return res.json();
}

export async function fetchRecipes(): Promise<PruningRecipe[]> {
  const res = await fetch(`${BASE_URL}/models/recipes`);
  if (!res.ok) throw new Error('Failed to fetch recipe gallery');
  return res.json();
}

export async function fetchModelSession(signal?: AbortSignal): Promise<ModelSessionStatus> {
  const res = await fetch(`${BASE_URL}/models/session`, { signal });
  if (!res.ok) throw new Error('Failed to check model session status');
  return res.json();
}

export async function unloadModelSession(): Promise<{ unloaded: boolean; session: ModelSessionStatus }> {
  const res = await fetch(`${BASE_URL}/models/session/unload`, { method: 'POST' });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to unload model session');
  }
  return res.json();
}

export async function cancelModelSessionStream(streamId?: string): Promise<void> {
  const query = streamId ? `?stream_id=${encodeURIComponent(streamId)}` : '';
  await fetch(`${BASE_URL}/models/session/cancel${query}`, { method: 'POST' }).catch(() => {});
}

export async function fetchChatPresets(
  runId: string,
  signal?: AbortSignal
): Promise<{
  run_id: string;
  model_id: string | null;
  checkpoint_available: boolean;
  presets: ChatPresetPrompt[];
  session: ModelSessionStatus;
}> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/chat/presets`, { signal });
  if (!res.ok) throw new Error('Failed to fetch prompt presets');
  return res.json();
}

export async function fetchChatVotes(runId: string, signal?: AbortSignal): Promise<ChatVotesResponse> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/chat/votes`, { signal });
  if (!res.ok) throw new Error('Failed to load battle votes');
  return res.json();
}

export async function recordChatVote(
  runId: string,
  payload: {
    prompt: string;
    winner: ChatVoteWinner;
    pruned_tokens?: number;
    baseline_tokens?: number;
    pruned_tokens_per_sec?: number;
    baseline_tokens_per_sec?: number;
  }
): Promise<{ run_id: string; tally: ChatVoteTally }> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/chat/votes`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to save vote');
  }
  return res.json();
}

export interface StreamChatPayload {
  messages: ChatMessage[];
  mode: 'pruned' | 'baseline' | 'battle';
  system_prompt?: string;
  use_chat_template?: boolean;
  chat_template?: string;
  max_new_tokens?: number;
  temperature?: number;
  device?: string;
}

export interface StreamChatCallbacks {
  onSession?: (data: {
    stream_id: string;
    mode: string;
    slot: 'pruned' | 'baseline';
    model_ref: string;
    phase: string;
    cache_hit: boolean;
  }) => void;
  onToken?: (data: { slot: 'pruned' | 'baseline'; text: string }) => void;
  onSlotDone?: (data: ChatSlotResult) => void;
  onError?: (data: { slot: string; message: string }) => void;
  onDone?: (data: { stream_id: string; cancelled: boolean; session: ModelSessionStatus }) => void;
}

export async function streamChatSession(
  runId: string,
  payload: StreamChatPayload,
  callbacks: StreamChatCallbacks,
  signal?: AbortSignal
): Promise<void> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/chat/stream`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Streaming chat request failed');
  }
  if (!res.body) {
    throw new Error('Streaming response body unavailable');
  }

  const reader = res.body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';

  const dispatchBlock = (block: string) => {
    let eventName = 'message';
    const dataLines: string[] = [];
    for (const rawLine of block.split(/\r?\n/)) {
      if (!rawLine || rawLine.startsWith(':')) continue;
      if (rawLine.startsWith('event:')) {
        eventName = rawLine.slice(6).trim();
      } else if (rawLine.startsWith('data:')) {
        dataLines.push(rawLine.slice(5).trim());
      }
    }
    if (dataLines.length === 0) return;
    let parsed: any;
    try {
      parsed = JSON.parse(dataLines.join('\n'));
    } catch {
      return;
    }
    if (eventName === 'session') callbacks.onSession?.(parsed);
    else if (eventName === 'token') callbacks.onToken?.(parsed);
    else if (eventName === 'slot_done') callbacks.onSlotDone?.(parsed);
    else if (eventName === 'error') callbacks.onError?.(parsed);
    else if (eventName === 'done') callbacks.onDone?.(parsed);
  };

  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    buffer += decoder.decode(value, { stream: true });
    let splitIdx = buffer.indexOf('\n\n');
    while (splitIdx !== -1) {
      const block = buffer.slice(0, splitIdx);
      buffer = buffer.slice(splitIdx + 2);
      dispatchBlock(block);
      splitIdx = buffer.indexOf('\n\n');
    }
  }
  const tail = buffer + decoder.decode();
  if (tail.trim()) dispatchBlock(tail);
}

export async function fetchServingApiKeys(
  signal?: AbortSignal
): Promise<{ keys: ServingApiKeyRecord[] }> {
  const res = await fetch(`${BASE_URL}/serving/keys`, { signal });
  if (!res.ok) throw new Error('Failed to load serving API keys');
  return res.json();
}

export async function createServingApiKey(
  name: string
): Promise<{ key: ServingApiKeyRecord; api_key: string; notice: string }> {
  const res = await fetch(`${BASE_URL}/serving/keys`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ name }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to create API key');
  }
  return res.json();
}

export async function rotateServingApiKey(
  keyId: string
): Promise<{ key: ServingApiKeyRecord; api_key: string; notice: string }> {
  const res = await fetch(`${BASE_URL}/serving/keys/${encodeURIComponent(keyId)}/rotate`, {
    method: 'POST',
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to rotate API key');
  }
  return res.json();
}

export async function revokeServingApiKey(
  keyId: string
): Promise<{ key: ServingApiKeyRecord; revoked: boolean }> {
  const res = await fetch(`${BASE_URL}/serving/keys/${encodeURIComponent(keyId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to revoke API key');
  }
  return res.json();
}

export async function fetchUploadedDatasets(
  signal?: AbortSignal
): Promise<{ datasets_dir: string; files: UploadedDatasetFile[] }> {
  const res = await fetch(`${BASE_URL}/datasets/uploaded`, { signal });
  if (!res.ok) throw new Error('Failed to load uploaded datasets');
  return res.json();
}

export async function uploadDatasetFile(file: File): Promise<UploadedDatasetFile> {
  const res = await fetch(`${BASE_URL}/datasets/upload`, {
    method: 'POST',
    headers: {
      'X-Filename': file.name,
      'Content-Type': 'application/octet-stream',
    },
    body: file,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to upload dataset file');
  }
  return res.json();
}

export async function deleteUploadedDataset(filename: string): Promise<void> {
  const res = await fetch(`${BASE_URL}/datasets/uploaded/${encodeURIComponent(filename)}`, {
    method: 'DELETE',
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to delete uploaded dataset');
  }
}

export async function previewDatasetTemplate(
  input: DatasetInput & { prompt_template?: string; limit?: number },
  signal?: AbortSignal
): Promise<{ template_applied: boolean; samples: DatasetPreviewSample[] }> {
  const res = await fetch(`${BASE_URL}/datasets/template-preview`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ ...input, limit: input.limit ?? 3 }),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to preview prompt template');
  }
  return res.json();
}

export async function runBaselineSanityCheck(
  payload: DatasetInput & {
    model_id: string;
    prompt_template?: string;
    scorer?: string;
    max_new_tokens?: number;
    device?: string;
    sample_limit?: number;
  },
  signal?: AbortSignal
): Promise<BaselineSanityResponse> {
  const res = await fetch(`${BASE_URL}/datasets/sanity-check`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
    signal,
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Baseline sanity check failed');
  }
  return res.json();
}

export async function searchHubModels(
  q: string,
  family?: string,
  limit = 12,
  signal?: AbortSignal
): Promise<{
  query: string;
  family: string | null;
  online: boolean;
  results: HubModelSearchItem[];
  error?: string | null;
}> {
  const params = new URLSearchParams({ q, limit: String(limit) });
  if (family) params.set('family', family);
  const res = await fetch(`${BASE_URL}/models/hub-search?${params.toString()}`, { signal });
  if (!res.ok) throw new Error('Failed to search Hugging Face Hub');
  return res.json();
}

export async function fetchLocalModelCache(signal?: AbortSignal): Promise<LocalCacheSummary> {
  const res = await fetch(`${BASE_URL}/models/cache`, { signal });
  if (!res.ok) throw new Error('Failed to scan local model cache');
  return res.json();
}

export async function deleteLocalCacheItem(payload: {
  kind: 'hf_cache' | 'run_intermediate';
  id: string;
  run_id?: string;
  confirm: boolean;
}): Promise<{ deleted: boolean; freed_bytes: number; path: string }> {
  const res = await fetch(`${BASE_URL}/models/cache/delete`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to delete cached item');
  }
  return res.json();
}

export async function fetchRunsPage(params: {
  status?: string;
  q?: string;
  tag?: string;
  pinnedOnly?: boolean;
  sort?: string;
  offset?: number;
  limit?: number;
  signal?: AbortSignal;
}): Promise<RunsPageResponse> {
  const query = new URLSearchParams();
  query.set('include_total', 'true');
  if (params.status) query.set('status', params.status);
  if (params.q) query.set('q', params.q);
  if (params.tag) query.set('tag', params.tag);
  if (params.pinnedOnly) query.set('pinned_only', 'true');
  if (params.sort) query.set('sort', params.sort);
  if (params.offset !== undefined) query.set('offset', String(params.offset));
  if (params.limit !== undefined) query.set('limit', String(params.limit));
  const res = await fetch(`${BASE_URL}/runs?${query.toString()}`, { signal: params.signal });
  if (!res.ok) throw new Error('Failed to fetch paginated runs library');
  return res.json();
}

export async function updateRunMetadata(
  runId: string,
  payload: { display_name?: string | null; notes?: string; tags?: string[]; pinned?: boolean }
): Promise<{ run_id: string; display_name: string | null; notes: string; tags: string[]; pinned: boolean }> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/metadata`, {
    method: 'PATCH',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to update run metadata');
  }
  return res.json();
}

export async function bulkDeleteRuns(runIds: string[], dryRun: boolean): Promise<BulkDeleteResponse> {
  const res = await fetch(`${BASE_URL}/runs/bulk-delete`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ run_ids: runIds, dry_run: dryRun }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Bulk delete failed');
  }
  return res.json();
}

export async function fetchRunCloneConfig(
  runId: string
): Promise<{ source_run_id: string; config: Partial<StartOptimizationRequest> }> {
  const res = await fetch(`${BASE_URL}/runs/${encodeURIComponent(runId)}/clone-config`);
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail || 'Failed to load run configuration for cloning');
  }
  return res.json();
}

export function getArtifactDownloadUrl(runId: string, name: string): string {
  return `${BASE_URL}/runs/${encodeURIComponent(runId)}/artifacts/download?name=${encodeURIComponent(name)}`;
}

export function getCheckpointArchiveUrl(runId: string, format: 'zip' | 'tar.gz' = 'tar.gz'): string {
  return `${BASE_URL}/runs/${encodeURIComponent(runId)}/checkpoint/archive?format=${encodeURIComponent(format)}`;
}
