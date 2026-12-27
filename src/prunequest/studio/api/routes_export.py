"""
Post-pruning quantization export and baseline-vs-pruned prompt smoke test routes
for PruneQuest Studio.
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import re
import shlex
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException

from prunequest.export.quantize import QuantizationConfig, QuantizedExporter
from prunequest.runs import RunManager
from prunequest.studio.api.routes_runs import _resolve_run
from prunequest.studio.schemas import (
    ExportMethodInfo,
    ExportOptionsResponse,
    PromptTestRequest,
    PromptTestResponse,
    PromptTestResult,
    QuantizeExportRequest,
    QuantizeExportResponse,
)
from prunequest.studio.security import sanitize_sensitive_data, validate_safe_path
from prunequest.studio.workers import JobManager
from prunequest.studio.workers.export_tasks import ExportTaskConflictError, ExportTaskManager

router = APIRouter(prefix="/api/v1/runs", tags=["export"])

ALLOWED_GGUF_OUTTYPES = (
    "q8_0",
    "f16",
    "bf16",
    "f32",
    "q4_0",
    "q4_1",
    "q5_0",
    "q5_1",
    "tq1_0",
    "tq2_0",
    "auto",
)

_ACTIVE_JOB_STATUSES = ("pending", "queued", "running", "cancelling")
_DEVICE_RE = re.compile(r"^(?:auto|cpu|mps|cuda(?::\d+)?)$")
_INSTALL_QUANT_CMD = (
    'pip install "prunequest[quantization] @ '
    'git+https://github.com/kaushikharsh99/PruneQuest.git"'
)


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _gguf_converter_path() -> Optional[str]:
    return os.environ.get("PRUNEQUEST_GGUF_CONVERTER") or shutil.which("convert_hf_to_gguf.py")


def _export_methods_info() -> List[ExportMethodInfo]:
    has_bnb = _has_module("bitsandbytes")
    has_gptq = _has_module("auto_gptq") or _has_module("gptqmodel")
    has_awq = _has_module("awq")
    has_gguf = bool(_gguf_converter_path())

    return [
        ExportMethodInfo(
            id="gguf",
            label="GGUF (llama.cpp / Ollama)",
            available=has_gguf,
            requirement_hint=(
                "Ready via convert_hf_to_gguf.py"
                if has_gguf
                else "Requires llama.cpp convert_hf_to_gguf.py on PATH or PRUNEQUEST_GGUF_CONVERTER."
            ),
            default_bits=None,
            needs_calibration=False,
            supports_gguf_outtype=True,
        ),
        ExportMethodInfo(
            id="bnb-4bit",
            label="bitsandbytes 4-bit",
            available=has_bnb,
            requirement_hint=(
                "Ready via bitsandbytes"
                if has_bnb
                else f"Install optional extra: {_INSTALL_QUANT_CMD}"
            ),
            default_bits=4,
            needs_calibration=False,
            supports_gguf_outtype=False,
        ),
        ExportMethodInfo(
            id="bnb-8bit",
            label="bitsandbytes 8-bit",
            available=has_bnb,
            requirement_hint=(
                "Ready via bitsandbytes"
                if has_bnb
                else f"Install optional extra: {_INSTALL_QUANT_CMD}"
            ),
            default_bits=8,
            needs_calibration=False,
            supports_gguf_outtype=False,
        ),
        ExportMethodInfo(
            id="gptq",
            label="GPTQ",
            available=has_gptq,
            requirement_hint=(
                "Ready via auto-gptq / gptqmodel"
                if has_gptq
                else "Install optional packages: pip install auto-gptq optimum"
            ),
            default_bits=4,
            needs_calibration=True,
            supports_gguf_outtype=False,
        ),
        ExportMethodInfo(
            id="awq",
            label="AWQ",
            available=has_awq,
            requirement_hint=(
                "Ready via autoawq"
                if has_awq
                else "Install optional package: pip install autoawq"
            ),
            default_bits=4,
            needs_calibration=True,
            supports_gguf_outtype=False,
        ),
    ]


def _slugify_name(raw: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", raw.strip().lower()).strip("-")
    return slug[:64] or "pruned-model"


def _build_runtime_snippets(method: str, output_path: str, run_id: str) -> Dict[str, str]:
    safe_path = output_path.replace("\r", "").replace("\n", "")
    quoted_path = shlex.quote(safe_path)
    model_tag = f"prunequest-{_slugify_name(run_id)}"

    if method == "gguf":
        quoted_modelfile_path = json.dumps(safe_path)
        return {
            "ollama_modelfile": f"FROM {quoted_modelfile_path}\nPARAMETER temperature 0.2\n",
            "ollama_command": f"ollama create {shlex.quote(model_tag)} -f Modelfile && ollama run {shlex.quote(model_tag)}",
            "llama_cpp_command": f'llama-cli -m {quoted_path} -p "Summarize what pruning changed."',
        }

    vllm_flags = ""
    if method == "bnb-4bit" or method == "bnb-8bit":
        vllm_flags = " --quantization bitsandbytes --load-format bitsandbytes"
    elif method == "gptq":
        vllm_flags = " --quantization gptq"
    elif method == "awq":
        vllm_flags = " --quantization awq"

    return {
        "vllm_command": f"vllm serve {quoted_path}{vllm_flags} --host 127.0.0.1 --port 8000",
    }


def _scan_existing_exports(run_dir: Path, run_id: str) -> List[Dict[str, Any]]:
    exports_root = run_dir / "exports" / "quantized"
    if not exports_root.is_dir():
        return []
    items: List[Dict[str, Any]] = []
    for meta_file in sorted(exports_root.glob("*/quantization_metadata.json")):
        try:
            validate_safe_path(str(meta_file), str(run_dir))
            data = json.loads(meta_file.read_text(encoding="utf-8"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        method = str(data.get("method", ""))
        out_path = str(data.get("output_path", ""))
        data["snippets"] = _build_runtime_snippets(method, out_path, run_id)
        items.append(sanitize_sensitive_data(data))
    return items


def _ensure_no_active_job(mgr: JobManager, target_job: Any = None) -> None:
    if target_job is not None and target_job.status in _ACTIVE_JOB_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=f"Cannot run export or prompt test while this run is active (status={target_job.status}).",
        )
    active = mgr.get_active_job()
    if active is not None and active.status in _ACTIVE_JOB_STATUSES:
        raise HTTPException(
            status_code=409,
            detail=f"GPU busy: optimization run '{active.run_id}' is currently {active.status}.",
        )
    active_task = ExportTaskManager().get_active_task()
    if active_task is not None:
        raise HTTPException(
            status_code=409,
            detail=f"GPU busy: {active_task.kind} task '{active_task.task_id}' is currently {active_task.status}.",
        )
    from prunequest.studio.workers.model_session import ModelSessionManager

    session_mgr = ModelSessionManager()
    if session_mgr.is_busy():
        raise HTTPException(
            status_code=409,
            detail="GPU busy: a streaming chat session is currently generating. Stop generation first.",
        )


def _resolve_run_metadata(run_dir: Optional[Path], job: Any) -> tuple[Optional[str], Optional[str]]:
    best_checkpoint: Optional[str] = None
    model_id: Optional[str] = None
    if run_dir is not None and run_dir.is_dir():
        details = RunManager.get_run(str(run_dir))
        if details is not None:
            best_checkpoint = details.best_checkpoint
            model_id = details.model_id
    if job is not None:
        if not best_checkpoint and job.result:
            best_checkpoint = job.result.get("best_checkpoint")
        if not model_id:
            model_id = job.request_params.get("model_id")
    return best_checkpoint, model_id


def _resolve_checkpoint_path(
    run_dir: Path,
    runs_root: str,
    recorded_checkpoint: Optional[str],
    requested_path: Optional[str],
) -> Path:
    if requested_path:
        try:
            safe = validate_safe_path(requested_path, str(run_dir))
        except ValueError:
            try:
                safe = validate_safe_path(requested_path, runs_root)
            except ValueError as exc:
                raise HTTPException(
                    status_code=400,
                    detail="Requested checkpoint_path must reside inside the run directory or runs root.",
                ) from exc
        resolved = Path(safe)
    else:
        if not recorded_checkpoint:
            raise HTTPException(status_code=404, detail="No best checkpoint recorded for this run.")
        resolved = Path(recorded_checkpoint).expanduser().resolve()
        in_run_dir = resolved.is_relative_to(run_dir.resolve())
        in_runs_root = resolved.is_relative_to(Path(runs_root).expanduser().resolve())
        if not (in_run_dir or in_runs_root):
            raise HTTPException(status_code=400, detail="Checkpoint path escapes authorized run directory.")

    if not resolved.exists():
        raise HTTPException(status_code=404, detail=f"Checkpoint not found on disk: '{resolved}'")
    return resolved


def _resolve_device(requested: str) -> str:
    clean = requested.strip().lower()
    if not _DEVICE_RE.match(clean):
        raise ValueError(f"Unsupported device '{requested}'. Use auto, cpu, mps, or cuda[:index].")
    if clean != "auto":
        return clean
    import torch

    if torch.cuda.is_available():
        return "cuda:0"
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def _generate_with_hf(
    model_ref: str,
    prompt: str,
    max_new_tokens: int,
    temperature: float,
    device: str,
) -> Dict[str, Any]:
    """Runs a single local Hugging Face generation call and releases memory afterward."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    target_device = _resolve_device(device)
    torch_dtype = torch.bfloat16 if target_device.startswith("cuda") else torch.float32
    model = None
    tokenizer = None
    t0 = time.perf_counter()
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_ref, trust_remote_code=False)
        model = AutoModelForCausalLM.from_pretrained(
            model_ref,
            torch_dtype=torch_dtype,
            trust_remote_code=False,
        )
        model.to(target_device)
        model.eval()
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {k: v.to(target_device) for k, v in inputs.items()}
        input_len = int(inputs["input_ids"].shape[-1])
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0.0,
        }
        if temperature > 0.0:
            gen_kwargs["temperature"] = temperature
        with torch.inference_mode():
            output_ids = model.generate(**inputs, **gen_kwargs)
        new_tokens = output_ids[0][input_len:]
        output_text = tokenizer.decode(new_tokens, skip_special_tokens=True)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        token_count = int(new_tokens.shape[-1])
        tokens_per_sec = round(token_count / max(elapsed_ms / 1000.0, 1e-6), 2)
        return {
            "model_ref": model_ref,
            "output_text": output_text,
            "latency_ms": elapsed_ms,
            "tokens_generated": token_count,
            "tokens_per_sec": tokens_per_sec,
            "error": None,
        }
    finally:
        del model
        del tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


@router.get("/{run_id}/export/options", response_model=ExportOptionsResponse)
def get_export_options(run_id: str):
    """Reports available quantization backends, checkpoint readiness, and past exports."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    best_checkpoint, model_id = _resolve_run_metadata(run_dir, job)
    ckpt_available = bool(best_checkpoint and Path(best_checkpoint).expanduser().exists())
    snippets = (
        _build_runtime_snippets("hf", str(Path(best_checkpoint).expanduser()), run_id)
        if ckpt_available and best_checkpoint
        else {}
    )
    return ExportOptionsResponse(
        run_id=run_id,
        model_id=model_id,
        best_checkpoint=best_checkpoint,
        checkpoint_available=ckpt_available,
        methods=_export_methods_info(),
        gguf_outtypes=list(ALLOWED_GGUF_OUTTYPES),
        existing_exports=_scan_existing_exports(run_dir, run_id),
        checkpoint_snippets=snippets,
    )


@router.post("/{run_id}/export/quantize", response_model=QuantizeExportResponse)
def export_quantized_checkpoint(run_id: str, req: QuantizeExportRequest):
    """Exports a pruned checkpoint using QuantizedExporter with strict path confinement."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    _ensure_no_active_job(mgr, job)

    if req.gguf_outtype not in ALLOWED_GGUF_OUTTYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported gguf_outtype '{req.gguf_outtype}'. Allowed: {', '.join(ALLOWED_GGUF_OUTTYPES)}",
        )
    if not _DEVICE_RE.match(req.device.strip().lower()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{req.device}'. Use auto, cpu, mps, or cuda[:index].",
        )

    recorded_checkpoint, _ = _resolve_run_metadata(run_dir, job)
    checkpoint_path = _resolve_checkpoint_path(run_dir, mgr.runs_root, recorded_checkpoint, req.checkpoint_path)

    from prunequest.studio.workers.model_session import ModelSessionManager

    ModelSessionManager().unload_if_idle()

    subdir_name = f"gguf-{req.gguf_outtype}" if req.method == "gguf" else req.method
    raw_output_dir = run_dir / "exports" / "quantized" / subdir_name
    safe_output_dir = validate_safe_path(str(raw_output_dir), str(run_dir))

    try:
        resolved_device = _resolve_device(req.device)
        cfg = QuantizationConfig(
            method=req.method,
            bits=req.bits,
            group_size=req.group_size,
            compute_dtype=req.compute_dtype,
            calibration_dataset=req.calibration_dataset,
            gguf_outtype=req.gguf_outtype,
            verify_smoke=req.verify_smoke,
        )
        result = QuantizedExporter.export_quantized(
            checkpoint_dir=str(checkpoint_path),
            output_dir=safe_output_dir,
            config=cfg,
            device=resolved_device,
        )
    except HTTPException:
        raise
    except (ValueError, ImportError, RuntimeError, FileNotFoundError) as exc:
        raise HTTPException(status_code=400, detail=str(sanitize_sensitive_data(str(exc)))) from exc

    return QuantizeExportResponse(
        run_id=run_id,
        method=result.method,
        output_path=result.output_path,
        metadata_path=result.metadata_path,
        smoke_passed=result.smoke_passed,
        smoke_message=str(sanitize_sensitive_data(result.smoke_message)),
        snippets=_build_runtime_snippets(result.method, result.output_path, run_id),
    )


@router.post("/{run_id}/prompt-test", response_model=PromptTestResponse)
def run_prompt_test(run_id: str, req: PromptTestRequest):
    """Runs a quick prompt smoke test comparing the pruned checkpoint against its baseline model."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    _ensure_no_active_job(mgr, job)

    clean_prompt = req.prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="Prompt must not be empty.")
    if not _DEVICE_RE.match(req.device.strip().lower()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{req.device}'. Use auto, cpu, mps, or cuda[:index].",
        )

    recorded_checkpoint, model_id = _resolve_run_metadata(run_dir, job)
    checkpoint_path = _resolve_checkpoint_path(run_dir, mgr.runs_root, recorded_checkpoint, None)

    try:
        pruned_raw = _generate_with_hf(
            model_ref=str(checkpoint_path),
            prompt=clean_prompt,
            max_new_tokens=req.max_new_tokens,
            temperature=req.temperature,
            device=req.device,
        )
        pruned_res = PromptTestResult(
            model_ref=str(pruned_raw["model_ref"]),
            output_text=str(sanitize_sensitive_data(pruned_raw["output_text"])),
            latency_ms=float(pruned_raw["latency_ms"]),
            tokens_generated=int(pruned_raw["tokens_generated"]),
            tokens_per_sec=float(pruned_raw["tokens_per_sec"]),
            error=str(sanitize_sensitive_data(pruned_raw["error"])) if pruned_raw.get("error") else None,
        )
    except Exception as exc:
        pruned_res = PromptTestResult(
            model_ref=str(checkpoint_path),
            output_text="",
            latency_ms=0.0,
            tokens_generated=0,
            tokens_per_sec=0.0,
            error=str(sanitize_sensitive_data(str(exc))),
        )

    baseline_res: Optional[PromptTestResult] = None
    if req.include_baseline and model_id:
        try:
            base_raw = _generate_with_hf(
                model_ref=model_id,
                prompt=clean_prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                device=req.device,
            )
            baseline_res = PromptTestResult(
                model_ref=str(base_raw["model_ref"]),
                output_text=str(sanitize_sensitive_data(base_raw["output_text"])),
                latency_ms=float(base_raw["latency_ms"]),
                tokens_generated=int(base_raw["tokens_generated"]),
                tokens_per_sec=float(base_raw["tokens_per_sec"]),
                error=str(sanitize_sensitive_data(base_raw["error"])) if base_raw.get("error") else None,
            )
        except Exception as exc:
            baseline_res = PromptTestResult(
                model_ref=model_id,
                output_text="",
                latency_ms=0.0,
                tokens_generated=0,
                tokens_per_sec=0.0,
                error=str(sanitize_sensitive_data(str(exc))),
            )

    return PromptTestResponse(
        run_id=run_id,
        prompt=clean_prompt,
        pruned=pruned_res,
        baseline=baseline_res,
    )


@router.post("/{run_id}/export/quantize/async", status_code=202)
def start_async_quantize_export(run_id: str, req: QuantizeExportRequest):
    """Starts a cancellable background quantization export task (#224)."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    _ensure_no_active_job(mgr, job)

    if req.gguf_outtype not in ALLOWED_GGUF_OUTTYPES:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported gguf_outtype '{req.gguf_outtype}'. Allowed: {', '.join(ALLOWED_GGUF_OUTTYPES)}",
        )
    if not _DEVICE_RE.match(req.device.strip().lower()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{req.device}'. Use auto, cpu, mps, or cuda[:index].",
        )

    recorded_checkpoint, _ = _resolve_run_metadata(run_dir, job)
    checkpoint_path = _resolve_checkpoint_path(run_dir, mgr.runs_root, recorded_checkpoint, req.checkpoint_path)
    subdir_name = f"gguf-{req.gguf_outtype}" if req.method == "gguf" else req.method
    safe_output_dir = validate_safe_path(str(run_dir / "exports" / "quantized" / subdir_name), str(run_dir))

    def _run(set_progress, is_cancelled):
        if is_cancelled():
            return {}
        from prunequest.studio.workers.model_session import ModelSessionManager

        ModelSessionManager().unload_if_idle()
        set_progress(f"Exporting {req.method.upper()} artifact…")
        resolved_device = _resolve_device(req.device)
        cfg = QuantizationConfig(
            method=req.method,
            bits=req.bits,
            group_size=req.group_size,
            compute_dtype=req.compute_dtype,
            calibration_dataset=req.calibration_dataset,
            gguf_outtype=req.gguf_outtype,
            verify_smoke=req.verify_smoke,
        )
        result = QuantizedExporter.export_quantized(
            checkpoint_dir=str(checkpoint_path),
            output_dir=safe_output_dir,
            config=cfg,
            device=resolved_device,
        )
        return QuantizeExportResponse(
            run_id=run_id,
            method=result.method,
            output_path=result.output_path,
            metadata_path=result.metadata_path,
            smoke_passed=result.smoke_passed,
            smoke_message=str(sanitize_sensitive_data(result.smoke_message)),
            snippets=_build_runtime_snippets(result.method, result.output_path, run_id),
        ).model_dump()

    try:
        task = ExportTaskManager().start_task(
            run_id=run_id,
            kind="quantize",
            runner=_run,
            initial_message=f"Queued {req.method.upper()} export",
        )
    except ExportTaskConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return task.to_dict()


@router.post("/{run_id}/prompt-test/async", status_code=202)
def start_async_prompt_test(run_id: str, req: PromptTestRequest):
    """Starts a cancellable background baseline-vs-pruned prompt smoke test (#224)."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    _ensure_no_active_job(mgr, job)

    clean_prompt = req.prompt.strip()
    if not clean_prompt:
        raise HTTPException(status_code=400, detail="Prompt must not be empty.")
    if not _DEVICE_RE.match(req.device.strip().lower()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{req.device}'. Use auto, cpu, mps, or cuda[:index].",
        )

    recorded_checkpoint, model_id = _resolve_run_metadata(run_dir, job)
    checkpoint_path = _resolve_checkpoint_path(run_dir, mgr.runs_root, recorded_checkpoint, None)

    def _run(set_progress, is_cancelled):
        set_progress("Generating pruned checkpoint output…")
        try:
            pruned_raw = _generate_with_hf(
                model_ref=str(checkpoint_path),
                prompt=clean_prompt,
                max_new_tokens=req.max_new_tokens,
                temperature=req.temperature,
                device=req.device,
            )
            pruned_res = PromptTestResult(
                model_ref=str(pruned_raw["model_ref"]),
                output_text=str(sanitize_sensitive_data(pruned_raw["output_text"])),
                latency_ms=float(pruned_raw["latency_ms"]),
                tokens_generated=int(pruned_raw["tokens_generated"]),
                tokens_per_sec=float(pruned_raw["tokens_per_sec"]),
                error=str(sanitize_sensitive_data(pruned_raw["error"])) if pruned_raw.get("error") else None,
            )
        except Exception as exc:
            pruned_res = PromptTestResult(
                model_ref=str(checkpoint_path),
                output_text="",
                latency_ms=0.0,
                tokens_generated=0,
                tokens_per_sec=0.0,
                error=str(sanitize_sensitive_data(str(exc))),
            )

        if is_cancelled():
            return {}

        baseline_res: Optional[PromptTestResult] = None
        if req.include_baseline and model_id:
            set_progress("Generating baseline model output…")
            try:
                base_raw = _generate_with_hf(
                    model_ref=model_id,
                    prompt=clean_prompt,
                    max_new_tokens=req.max_new_tokens,
                    temperature=req.temperature,
                    device=req.device,
                )
                baseline_res = PromptTestResult(
                    model_ref=str(base_raw["model_ref"]),
                    output_text=str(sanitize_sensitive_data(base_raw["output_text"])),
                    latency_ms=float(base_raw["latency_ms"]),
                    tokens_generated=int(base_raw["tokens_generated"]),
                    tokens_per_sec=float(base_raw["tokens_per_sec"]),
                    error=str(sanitize_sensitive_data(base_raw["error"])) if base_raw.get("error") else None,
                )
            except Exception as exc:
                baseline_res = PromptTestResult(
                    model_ref=model_id,
                    output_text="",
                    latency_ms=0.0,
                    tokens_generated=0,
                    tokens_per_sec=0.0,
                    error=str(sanitize_sensitive_data(str(exc))),
                )

        return PromptTestResponse(
            run_id=run_id,
            prompt=clean_prompt,
            pruned=pruned_res,
            baseline=baseline_res,
        ).model_dump()

    try:
        task = ExportTaskManager().start_task(
            run_id=run_id,
            kind="prompt_test",
            runner=_run,
            initial_message="Queued prompt smoke test",
        )
    except ExportTaskConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    return task.to_dict()


@router.get("/{run_id}/tasks/{task_id}")
def get_export_task_status(run_id: str, task_id: str):
    """Returns current status, progress message, and result/error for a background task."""
    task = ExportTaskManager().get_task(task_id, run_id=run_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found for run '{run_id}'.")
    return task.to_dict()


@router.post("/{run_id}/tasks/{task_id}/cancel")
def cancel_export_task(run_id: str, task_id: str):
    """Requests cooperative cancellation for a background export or prompt-test task."""
    task = ExportTaskManager().cancel_task(task_id, run_id=run_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found for run '{run_id}'.")
    return task.to_dict()
