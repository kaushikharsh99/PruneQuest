"""
Pydantic schemas for PruneQuest Studio API.
"""

from typing import Optional, List, Dict, Any, Literal
from pydantic import BaseModel, Field


class SystemDeviceInfo(BaseModel):
    id: str
    label: str
    backend: str
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0


class OptionalExtraStatus(BaseModel):
    installed: bool
    details: str
    install_command: str


class HfAuthStatus(BaseModel):
    logged_in: bool
    username: Optional[str] = None
    source: Optional[str] = None


class SystemInfoResponse(BaseModel):
    os_name: str
    python_version: str
    torch_version: str
    cuda_available: bool
    device_name: str
    vram_total_gb: float
    vram_free_gb: float
    ram_total_gb: float
    ram_free_gb: float
    cpu_cores: int
    backend: str = "cpu"
    mps_available: bool = False
    free_disk_gb: float = 0.0
    available_devices: List[SystemDeviceInfo] = Field(default_factory=list)
    prunequest_version: str = ""
    cuda_version: Optional[str] = None
    rocm_version: Optional[str] = None
    driver_version: Optional[str] = None
    runs_root: str = ""
    cloudflared_available: bool = False
    proxy_hosts_configured: bool = False
    optional_extras: Dict[str, OptionalExtraStatus] = Field(default_factory=dict)
    hf_auth: Optional[HfAuthStatus] = None


class ModelInspectRequest(BaseModel):
    model_id: str
    revision: Optional[str] = None


class ModelInspectResponse(BaseModel):
    model_id: str
    revision: Optional[str] = None
    supported: bool
    architecture: str
    tier: str
    num_layers: Optional[int] = None
    hidden_size: Optional[int] = None
    intermediate_size: Optional[int] = None
    num_heads: Optional[int] = None
    estimated_params: Optional[int] = None
    estimated_weights_gb: Optional[float] = None
    recommendations: Optional[str] = None
    error: Optional[str] = None


class BenchmarkInfo(BaseModel):
    name: str
    description: str
    category: str
    recommended: bool = False
    available: bool = True
    requires_extra: Optional[Literal["eval"]] = None


class DatasetInspectRequest(BaseModel):
    source: str
    input_column: Optional[str] = None
    target_column: Optional[str] = None
    split: Optional[str] = None


class BenchmarkConstraintItem(BaseModel):
    benchmark: str
    retention: float = Field(default=0.99, gt=0.0, le=1.0)


class OptimizationPreflightRequest(BaseModel):
    model_id: str
    benchmark: str = "gsm8k"
    dataset: Optional[str] = None
    input_column: Optional[str] = None
    target_column: Optional[str] = None
    metric: Optional[str] = None
    retain: float = Field(default=0.99, gt=0.0, le=1.0)
    preset: str = "balanced"
    strategy: str = "auto"
    device: str = "auto"
    output_dir: Optional[str] = None
    batch_size: Optional[int] = Field(default=None, gt=0)
    max_iterations: Optional[int] = Field(default=None, gt=0)
    calibration_dataset: Optional[str] = None
    split: Optional[str] = None
    model_revision: Optional[str] = None
    benchmark_constraints: Optional[List[BenchmarkConstraintItem]] = None


class OptimizationPreflightResponse(BaseModel):
    valid: bool
    model_id: str
    architecture: str
    strategy: str
    device: str
    weights_gb: float
    estimated_peak_memory_gb: float
    hardware_memory_gb: float
    preset: str
    target_retention: float
    max_iterations: int
    batch_size: int
    disk_space_available_gb: float
    disk_space_required_gb: float
    disk_sufficient: bool
    warnings: List[str] = Field(default_factory=list)
    errors: List[str] = Field(default_factory=list)


class StartOptimizationRequest(BaseModel):
    model_id: str
    benchmark: str = "gsm8k"
    dataset: Optional[str] = None
    input_column: Optional[str] = None
    target_column: Optional[str] = None
    metric: Optional[str] = None
    retain: float = Field(default=0.99, gt=0.0, le=1.0)
    preset: str = "balanced"
    strategy: str = "auto"
    device: str = "auto"
    output_dir: Optional[str] = None
    batch_size: Optional[int] = Field(default=None, gt=0)
    max_iterations: Optional[int] = Field(default=None, gt=0)
    calibration_dataset: Optional[str] = None
    split: Optional[str] = None
    model_revision: Optional[str] = None
    benchmark_constraints: Optional[List[BenchmarkConstraintItem]] = None
    allow_zero_baseline: bool = False


class StartOptimizationResponse(BaseModel):
    job_id: str
    run_id: str
    status: str
    message: str


class JobStatusResponse(BaseModel):
    job_id: str
    run_id: str
    status: str  # pending, running, cancelling, completed, failed, interrupted
    model_id: str
    benchmark: str
    created_at: str
    started_at: Optional[str] = None
    finished_at: Optional[str] = None
    progress: Dict[str, Any] = Field(default_factory=dict)
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None


class ExportMethodInfo(BaseModel):
    id: Literal["gguf", "bnb-4bit", "bnb-8bit", "gptq", "awq"]
    label: str
    available: bool
    requirement_hint: str
    default_bits: Optional[int] = None
    needs_calibration: bool = False
    supports_gguf_outtype: bool = False


class ExportOptionsResponse(BaseModel):
    run_id: str
    model_id: Optional[str] = None
    best_checkpoint: Optional[str] = None
    checkpoint_available: bool
    methods: List[ExportMethodInfo] = Field(default_factory=list)
    gguf_outtypes: List[str] = Field(default_factory=list)
    existing_exports: List[Dict[str, Any]] = Field(default_factory=list)
    checkpoint_snippets: Dict[str, str] = Field(default_factory=dict)


class QuantizeExportRequest(BaseModel):
    method: Literal["bnb-4bit", "bnb-8bit", "gptq", "awq", "gguf"]
    bits: int = Field(default=4, ge=4, le=8)
    group_size: int = Field(default=128, gt=0)
    compute_dtype: Literal["bfloat16", "float16", "float32"] = "bfloat16"
    gguf_outtype: str = "q8_0"
    calibration_dataset: Optional[str] = None
    checkpoint_path: Optional[str] = None
    device: str = "auto"
    verify_smoke: bool = True


class QuantizeExportResponse(BaseModel):
    run_id: str
    method: str
    output_path: str
    metadata_path: str
    smoke_passed: bool
    smoke_message: str
    snippets: Dict[str, str] = Field(default_factory=dict)


class PromptTestRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    max_new_tokens: int = Field(default=64, ge=1, le=512)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    include_baseline: bool = True
    device: str = "auto"


class PromptTestResult(BaseModel):
    model_ref: str
    output_text: str
    latency_ms: float
    tokens_generated: int
    tokens_per_sec: float
    error: Optional[str] = None


class PromptTestResponse(BaseModel):
    run_id: str
    prompt: str
    pruned: PromptTestResult
    baseline: Optional[PromptTestResult] = None


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., max_length=8000)


class ChatStreamRequest(BaseModel):
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=64)
    mode: Literal["pruned", "baseline", "battle"] = "pruned"
    system_prompt: Optional[str] = Field(default=None, max_length=4000)
    use_chat_template: bool = True
    chat_template: Optional[str] = Field(default=None, max_length=8000)
    max_new_tokens: int = Field(default=128, ge=1, le=1024)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    device: str = "auto"
    ttl_sec: Optional[int] = Field(default=None, ge=30, le=3600)


class ChatVoteRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=4000)
    winner: Literal["pruned", "baseline", "tie", "both_bad"]
    pruned_tokens: Optional[int] = Field(default=None, ge=0)
    baseline_tokens: Optional[int] = Field(default=None, ge=0)
    pruned_tokens_per_sec: Optional[float] = Field(default=None, ge=0.0)
    baseline_tokens_per_sec: Optional[float] = Field(default=None, ge=0.0)


class ApiKeyCreateRequest(BaseModel):
    name: str = Field(default="Local API Key", min_length=1, max_length=80)


class OpenAIChatCompletionRequest(BaseModel):
    model: str = Field(..., min_length=1, max_length=200)
    messages: List[ChatMessage] = Field(..., min_length=1, max_length=64)
    system_prompt: Optional[str] = Field(default=None, max_length=4000)
    max_tokens: int = Field(default=256, ge=1, le=2048)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    stream: bool = False
    device: str = "auto"
