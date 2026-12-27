export interface SystemDeviceInfo {
  id: string;
  label: string;
  backend: string;
  vram_total_gb: number;
  vram_free_gb: number;
}

export interface OptionalExtraStatus {
  installed: boolean;
  details: string;
  install_command: string;
}

export interface HfAuthStatus {
  logged_in: boolean;
  username?: string | null;
  source?: string | null;
}

export interface SystemInfo {
  os_name: string;
  python_version: string;
  torch_version: string;
  cuda_available: boolean;
  device_name: string;
  vram_total_gb: number;
  vram_free_gb: number;
  ram_total_gb: number;
  ram_free_gb: number;
  cpu_cores: number;
  backend?: string;
  mps_available?: boolean;
  free_disk_gb?: number;
  available_devices?: SystemDeviceInfo[];
  prunequest_version?: string;
  cuda_version?: string | null;
  rocm_version?: string | null;
  driver_version?: string | null;
  runs_root?: string;
  cloudflared_available?: boolean;
  proxy_hosts_configured?: boolean;
  optional_extras?: Record<string, OptionalExtraStatus>;
  hf_auth?: HfAuthStatus | null;
}

export interface SystemDiagnosticsResponse extends SystemInfo {
  latest_version?: string | null;
  update_available?: boolean;
  checked_updates?: boolean;
  checked_hf?: boolean;
}

export interface ModelInspectResult {
  model_id: string;
  revision?: string | null;
  supported: boolean;
  architecture: string;
  tier: string;
  num_layers?: number;
  hidden_size?: number;
  intermediate_size?: number;
  num_heads?: number;
  estimated_params?: number;
  estimated_weights_gb?: number;
  recommendations?: string;
  error?: string;
}

export interface BenchmarkInfo {
  name: string;
  description: string;
  category: string;
  recommended: boolean;
  available: boolean;
  requires_extra: 'eval' | null;
}

export interface DatasetInput {
  source: string;
  input_column?: string;
  target_column?: string;
}

export interface DatasetValidationResult {
  valid: boolean;
  errors: string[];
  warnings: string[];
  summary: {
    partition_counts: Record<string, number>;
    task_type: string;
    recommended_scorer: string;
  };
}

export interface DatasetPreviewSample {
  id: string;
  rendered_prompt: string;
  target: string;
}

export interface DatasetInspectResult {
  source: string;
  source_type: string;
  detected_task: string;
  schema_info: {
    columns: string[];
    num_records: number;
    available_splits: string[];
  };
  field_mapping: {
    input_column: string | null;
    target_column: string | null;
    confidence: string;
  };
  warnings: string[];
}

export interface PreflightResponse {
  valid: boolean;
  model_id: string;
  architecture: string;
  strategy: string;
  device: string;
  weights_gb: number;
  estimated_peak_memory_gb: number;
  hardware_memory_gb: number;
  preset: string;
  target_retention: number;
  max_iterations: number;
  batch_size: number;
  disk_space_available_gb: number;
  disk_space_required_gb: number;
  disk_sufficient: boolean;
  warnings: string[];
  errors: string[];
}

export interface StartOptimizationRequest {
  model_id: string;
  benchmark?: string;
  dataset?: string;
  input_column?: string;
  target_column?: string;
  metric?: string;
  retain?: number;
  preset?: string;
  strategy?: string;
  device?: string;
  output_dir?: string;
  batch_size?: number;
  max_iterations?: number;
  calibration_dataset?: string;
  split?: string;
  model_revision?: string;
  benchmark_constraints?: BenchmarkConstraintItem[];
  allow_zero_baseline?: boolean;
}

export interface BenchmarkConstraintItem {
  benchmark: string;
  retention: number;
}

export interface FrontierCheckpoint {
  iteration_id: string;
  params: number;
  param_retention_pct: number;
  accuracy: number;
  accuracy_retention_pct: number;
  checkpoint_path: string;
  artifact_available: boolean;
}

export interface RunArtifactsResponse {
  run_id: string;
  resolved_config_yaml?: string | null;
  history_csv?: string | null;
  pareto_frontier_json?: string | null;
}

export interface ActiveOptimizationJob {
  job_id: string;
  run_id: string;
  status: string;
  model_id: string;
  benchmark: string;
  retention_target_pct: number;
  created_at: string;
  started_at?: string | null;
  progress: Record<string, any>;
  error?: string | null;
}

export type ActiveOptimization =
  | { active: false; job: null }
  | { active: true; job: ActiveOptimizationJob };

export interface RunSummaryItem {
  run_id: string;
  model_id: string;
  strategy: string;
  benchmark: string;
  status: string;
  compression_pct: number;
  accuracy_retention_pct: number;
  retention_target_pct?: number | null;
  best_checkpoint?: string;
  created_at: string;
  resumable: boolean;
  run_dir: string;
  baseline_accuracy?: number | null;
  zero_baseline?: boolean;
  display_name?: string | null;
  notes?: string;
  tags?: string[];
  pinned?: boolean;
}

export interface RunDetailItem {
  run_id: string;
  schema_version: number;
  model_id: string;
  strategy: string;
  benchmark: string;
  preset: string;
  device: string;
  status: string;
  resumable: boolean;
  retention_target_pct: number;
  original_parameters: number;
  final_parameters: number;
  parameters_pruned: number;
  compression_pct: number;
  baseline_accuracy: number;
  final_accuracy: number;
  accuracy_retention_pct: number;
  best_checkpoint?: string | null;
  reload_verified: boolean;
  elapsed_time_sec: number;
  created_at: string;
  run_dir: string;
  reports_dir: string;
  progress?: Record<string, any>;
  error?: string;
  display_name?: string | null;
  notes?: string;
  tags?: string[];
  pinned?: boolean;
}

export interface OptimizationEventPayload {
  event_id?: string;
  run_id: string;
  sequence?: number;
  event_type: string;
  category?: string;
  phase: string;
  timestamp: string;
  payload: Record<string, any>;
}

export type QuantExportMethodId = 'gguf' | 'bnb-4bit' | 'bnb-8bit' | 'gptq' | 'awq';

export interface ExportMethodInfo {
  id: QuantExportMethodId;
  label: string;
  available: boolean;
  requirement_hint: string;
  default_bits?: number | null;
  needs_calibration: boolean;
  supports_gguf_outtype: boolean;
}

export interface ExistingExportArtifact {
  method: string;
  bits?: number | null;
  group_size?: number;
  compute_dtype?: string | null;
  gguf_outtype?: string | null;
  source_checkpoint?: string;
  output_path: string;
  smoke_passed: boolean;
  smoke_message?: string;
  snippets?: Record<string, string>;
}

export interface ExportOptionsResponse {
  run_id: string;
  model_id?: string | null;
  best_checkpoint?: string | null;
  checkpoint_available: boolean;
  methods: ExportMethodInfo[];
  gguf_outtypes: string[];
  existing_exports: ExistingExportArtifact[];
  checkpoint_snippets: Record<string, string>;
}

export interface QuantizeExportRequest {
  method: QuantExportMethodId;
  bits?: number;
  group_size?: number;
  compute_dtype?: 'bfloat16' | 'float16' | 'float32';
  gguf_outtype?: string;
  calibration_dataset?: string;
  device?: string;
  verify_smoke?: boolean;
}

export interface QuantizeExportResponse {
  run_id: string;
  method: string;
  output_path: string;
  metadata_path: string;
  smoke_passed: boolean;
  smoke_message: string;
  snippets: Record<string, string>;
}

export interface PromptTestRequest {
  prompt: string;
  max_new_tokens?: number;
  temperature?: number;
  include_baseline?: boolean;
  device?: string;
}

export interface PromptTestResult {
  model_ref: string;
  output_text: string;
  latency_ms: number;
  tokens_generated: number;
  tokens_per_sec: number;
  error?: string | null;
}

export interface PromptTestResponse {
  run_id: string;
  prompt: string;
  pruned: PromptTestResult;
  baseline?: PromptTestResult | null;
}

export interface PruningRecipe {
  id: string;
  title: string;
  family: string;
  model_id: string;
  params_label: string;
  benchmark: string;
  retain: number;
  preset: string;
  strategy: string;
  estimated_min_vram_gb: number;
  recommended_device: string;
  description: string;
  tags: string[];
  requires_eval_extra: boolean;
  cli_command: string;
}

export interface ModelSessionStatus {
  loaded: boolean;
  model_ref: string | null;
  device: string | null;
  dtype: string | null;
  idle_sec: number;
  ttl_sec: number;
  expires_in_sec: number;
  busy: boolean;
  stream_id: string | null;
  has_chat_template: boolean;
}

export interface ChatMessage {
  role: 'system' | 'user' | 'assistant';
  content: string;
}

export interface ChatPresetPrompt {
  id: string;
  label: string;
  prompt: string;
}

export interface ChatSlotResult {
  slot: 'pruned' | 'baseline';
  model_ref: string;
  output_text: string;
  latency_ms: number;
  first_token_ms: number | null;
  tokens_generated: number;
  tokens_per_sec: number;
  cache_hit: boolean;
  template_used: boolean;
  cancelled: boolean;
  error?: string | null;
}

export type ChatVoteWinner = 'pruned' | 'baseline' | 'tie' | 'both_bad';

export interface ChatVoteTally {
  pruned: number;
  baseline: number;
  tie: number;
  both_bad: number;
  total: number;
}

export interface ChatVoteRecord {
  vote_id: string;
  timestamp: string;
  prompt: string;
  winner: ChatVoteWinner;
  pruned_tokens?: number | null;
  baseline_tokens?: number | null;
  pruned_tokens_per_sec?: number | null;
  baseline_tokens_per_sec?: number | null;
}

export interface ChatVotesResponse {
  run_id: string;
  tally: ChatVoteTally;
  votes: ChatVoteRecord[];
}

export interface ServingApiKeyRecord {
  key_id: string;
  name: string;
  prefix: string;
  created_at: string;
  last_used_at: string | null;
  revoked_at: string | null;
  active: boolean;
}

export interface UploadedDatasetFile {
  filename: string;
  path: string;
  size_bytes: number;
  extension: string;
  created_at?: string;
}

export interface BaselineSanityResultRow {
  id: string;
  prompt: string;
  expected: string;
  predicted: string;
  matched: boolean;
  scorer_note: string;
  error?: string | null;
}

export interface BaselineSanityResponse {
  model_id: string;
  source: string;
  scorer: string;
  samples_checked: number;
  correct_count: number;
  accuracy: number;
  all_zero_warning: boolean;
  warning?: string | null;
  results: BaselineSanityResultRow[];
}

export interface HubModelSearchItem {
  model_id: string;
  family: string;
  compatible: boolean;
  compatibility_badge: string;
  downloads: number;
  likes: number;
  pipeline_tag?: string | null;
  gated: boolean;
}

export interface LocalCachedModel {
  dir_name: string;
  repo_id: string;
  path: string;
  size_bytes: number;
  size_mb: number;
  revisions_count: number;
}

export interface LocalRunIntermediate {
  run_id: string;
  name: string;
  path: string;
  size_bytes: number;
  size_mb: number;
  is_active_run: boolean;
}

export interface LocalCacheSummary {
  hf_cache_dir: string;
  hf_models: LocalCachedModel[];
  hf_cache_total_bytes: number;
  hf_cache_total_mb: number;
  runs_intermediates: LocalRunIntermediate[];
  runs_intermediate_total_bytes: number;
  runs_intermediate_total_mb: number;
  free_disk_gb: number;
}

export interface RunsPageResponse {
  items: RunSummaryItem[];
  total: number;
  offset: number;
  limit: number | null;
}

export interface BulkDeleteResponse {
  dry_run: boolean;
  deletable: Array<{ run_id: string; size_bytes: number; size_mb: number }>;
  skipped: Array<{ run_id: string; reason: string }>;
  reclaim_bytes: number;
  reclaim_mb: number;
  deleted_count: number;
}
