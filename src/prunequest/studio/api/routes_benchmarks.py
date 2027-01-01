"""
Benchmark, Dataset inspection, safe drag-and-drop upload, prompt-template preview,
and 5-sample baseline sanity dry-run API routes for PruneQuest Studio (#236).
"""

from __future__ import annotations

import os
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.datasets import DatasetInspector
from prunequest.studio.api import routes_chat
from prunequest.studio.api.routes_export import _DEVICE_RE, _ensure_no_active_job, _resolve_device
from prunequest.studio.schemas import BenchmarkInfo
from prunequest.studio.security import sanitize_sensitive_data, validate_safe_path
from prunequest.studio.workers import JobManager
from prunequest.studio.workers.model_session import ModelSessionManager, SessionBusyError

router = APIRouter(prefix="/api/v1", tags=["benchmarks"])

ALLOWED_UPLOAD_EXTENSIONS = {".jsonl", ".json", ".csv", ".parquet"}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
_FILENAME_SAFE_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_CHOICE_RE = re.compile(r"^\s*\(?([A-Ea-e])\)?(?:[\s.:,]|$)")

DEFAULT_BENCHMARKS: List[BenchmarkInfo] = [
    BenchmarkInfo(
        name="gsm8k",
        description="Grade School Math 8K - multi-step mathematical reasoning with strict exact match",
        category="math",
        recommended=True,
    ),
    BenchmarkInfo(
        name="arc_challenge",
        description="AI2 Reasoning Challenge (Challenge Set) - multi-choice science questions",
        category="reasoning",
        recommended=True,
    ),
    BenchmarkInfo(
        name="mmlu",
        description="Massive Multitask Language Understanding across 57 academic subjects",
        category="general_knowledge",
        recommended=False,
    ),
    BenchmarkInfo(
        name="hellaswag",
        description="Challenging sentence completion testing grounded commonsense reasoning",
        category="commonsense",
        recommended=False,
    ),
    BenchmarkInfo(
        name="winogrande",
        description="Commonsense reasoning pronoun resolution benchmark",
        category="commonsense",
        recommended=False,
    ),
]


class DatasetActionRequest(BaseModel):
    source: str
    input_column: Optional[str] = None
    target_column: Optional[str] = None
    split: Optional[str] = None
    limit: int = 3


@router.get("/benchmarks", response_model=List[BenchmarkInfo])
def get_benchmarks():
    """List benchmarks with availability for the current Studio installation."""
    known = {b.name: b for b in DEFAULT_BENCHMARKS}
    registered = BenchmarkRegistry.list_benchmarks(include_unavailable=True)
    names = dict.fromkeys((*known, *registered))
    result = []
    for name in names:
        metadata = registered.get(name)
        if metadata is None:
            continue
        is_harness = metadata["source"] == "lm_evaluation_harness"
        available = metadata.get("available", True)
        info = known.get(name) or BenchmarkInfo(
            name=name,
            description=f"Registered PruneQuest benchmark '{name}'",
            category="registered",
        )
        result.append(info.model_copy(update={
            "available": available,
            "requires_extra": "eval" if is_harness else None,
        }))
    return result


@router.post("/datasets/inspect")
def inspect_dataset(req: DatasetActionRequest):
    """Inspects custom dataset schema, detected columns, and inferred task type."""
    try:
        report = DatasetInspector.inspect(
            source=req.source,
            explicit_input=req.input_column,
            explicit_target=req.target_column,
            split=req.split,
        )
        return {
            "source": report.source,
            "source_type": report.source_type,
            "detected_task": report.task_type,
            "schema_info": {
                "columns": report.columns,
                "num_records": report.total_samples or 0,
                "available_splits": report.detected_splits,
            },
            "field_mapping": {
                "input_column": report.input_column,
                "target_column": report.target_column,
                "confidence": report.mapping_confidence,
            },
            "sample_preview": report.sample_preview,
            "warnings": report.warnings,
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/datasets/preview")
def preview_dataset(req: DatasetActionRequest):
    """Previews formatted prompt and target completion examples."""
    try:
        samples = DatasetInspector.preview(
            source=req.source,
            explicit_input=req.input_column,
            explicit_target=req.target_column,
            limit=req.limit,
            split=req.split,
        )
        return {"samples": samples}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/datasets/validate")
def validate_dataset(req: DatasetActionRequest):
    """Validates split partitioning, schema cleanliness, and data leakage absence."""
    try:
        report = DatasetInspector.validate(
            source=req.source,
            explicit_input=req.input_column,
            explicit_target=req.target_column,
            split=req.split,
        )
        return {
            "valid": report.is_valid,
            "errors": report.errors,
            "warnings": report.warnings,
            "summary": {
                "partition_counts": report.partition_counts,
                "task_type": report.task_type,
                "recommended_scorer": report.scorer,
            },
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


def _datasets_root() -> Path:
    env_dir = os.environ.get("PRUNEQUEST_DATASETS_DIR", "").strip()
    if env_dir:
        root = Path(env_dir).expanduser().resolve()
    else:
        root = Path(JobManager().runs_root).expanduser().resolve().parent / "datasets"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _sanitize_upload_filename(raw_name: str) -> str:
    base = Path(raw_name.replace("\\", "/")).name.strip()
    if not base:
        raise HTTPException(status_code=400, detail="Missing filename in X-Filename header.")
    ext = Path(base).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_UPLOAD_EXTENSIONS))
        raise HTTPException(status_code=400, detail=f"Unsupported file extension '{ext}'. Allowed: {allowed}")
    stem = _FILENAME_SAFE_RE.sub("-", Path(base).stem).strip("-.")[:60] or "dataset"
    return f"{stem}-{uuid.uuid4().hex[:8]}{ext}"


def _render_safe_template(template: Optional[str], raw_input: str, target: str, fallback_prompt: str) -> tuple[str, bool]:
    """Literal placeholder substitution (never uses str.format so attribute access is impossible)."""
    if not template or not template.strip():
        return fallback_prompt, False
    rendered = template.replace("{input}", raw_input).replace("{target}", target)
    return rendered, True


def _extract_final_number(text: str) -> Optional[float]:
    marker = text.split("####")[-1] if "####" in text else text
    matches = _NUMBER_RE.findall(marker.replace(",", ""))
    if not matches:
        return None
    try:
        return float(matches[-1])
    except ValueError:
        return None


def _score_sanity_prediction(predicted: str, expected: str, scorer: str) -> tuple[bool, str]:
    pred_clean = predicted.strip()
    exp_clean = expected.strip()
    if not exp_clean:
        return False, "empty expected target"
    scorer_key = (scorer or "exact_match").strip().lower()

    if any(tok in scorer_key for tok in ("math", "numeric", "gsm8k")):
        exp_num = _extract_final_number(exp_clean)
        pred_num = _extract_final_number(pred_clean)
        if exp_num is not None and pred_num is not None:
            ok = abs(pred_num - exp_num) <= 1e-6
            return ok, f"numeric {pred_num:g} vs {exp_num:g}"
        return pred_clean.lower() == exp_clean.lower(), "numeric fallback exact match"

    if "choice" in scorer_key or "mcq" in scorer_key:
        exp_m = _CHOICE_RE.match(exp_clean)
        pred_m = _CHOICE_RE.match(pred_clean)
        if exp_m and pred_m:
            return exp_m.group(1).upper() == pred_m.group(1).upper(), f"choice {pred_m.group(1).upper()} vs {exp_m.group(1).upper()}"
        return False, "could not extract choice letter"

    if pred_clean.lower() == exp_clean.lower():
        return True, "exact match"
    if exp_clean.lower() in pred_clean.lower():
        return True, "target contained in output"
    return False, "mismatch"


class TemplatePreviewRequest(BaseModel):
    source: str
    input_column: Optional[str] = None
    target_column: Optional[str] = None
    split: Optional[str] = None
    prompt_template: Optional[str] = Field(default=None, max_length=4000)
    limit: int = Field(default=3, ge=1, le=10)


class BaselineSanityRequest(BaseModel):
    model_id: str = Field(..., min_length=1, max_length=256)
    source: str = Field(..., min_length=1, max_length=1024)
    input_column: Optional[str] = None
    target_column: Optional[str] = None
    split: Optional[str] = None
    prompt_template: Optional[str] = Field(default=None, max_length=4000)
    scorer: Optional[str] = None
    max_new_tokens: int = Field(default=64, ge=1, le=256)
    device: str = "auto"
    sample_limit: int = Field(default=5, ge=1, le=5)


def _generate_sanity_prediction(
    model_id: str,
    prompt: str,
    max_new_tokens: int,
    device: str,
) -> str:
    """Runs a single deterministic generation through the shared ModelSessionManager."""
    session_mgr = ModelSessionManager()
    stream_id, cancel_event = session_mgr.begin_stream()
    try:
        target_device = _resolve_device(device)
        loaded_slot, _ = session_mgr.ensure_loaded(
            model_ref=model_id,
            device=target_device,
            loader=routes_chat._load_model_for_session,
        )
        chunks: List[str] = []
        for chunk in routes_chat._stream_tokens_from_model(
            model=loaded_slot.model,
            tokenizer=loaded_slot.tokenizer,
            device=target_device,
            rendered_prompt=prompt,
            max_new_tokens=max_new_tokens,
            temperature=0.0,
            cancel_event=cancel_event,
        ):
            chunks.append(chunk)
        return "".join(chunks)
    finally:
        session_mgr.end_stream(stream_id)


@router.get("/datasets/uploaded")
def list_uploaded_datasets():
    """Lists datasets uploaded into the managed Studio `datasets/` workspace."""
    root = _datasets_root()
    items: List[Dict[str, Any]] = []
    for child in sorted(root.iterdir(), key=lambda p: p.stat().st_mtime if p.exists() else 0, reverse=True):
        if not child.is_file() or child.suffix.lower() not in ALLOWED_UPLOAD_EXTENSIONS:
            continue
        stat = child.stat()
        items.append(
            {
                "filename": child.name,
                "path": str(child.resolve()),
                "size_bytes": stat.st_size,
                "extension": child.suffix.lower(),
                "created_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
            }
        )
    return {"datasets_dir": str(root), "files": items}


@router.post("/datasets/upload", status_code=201)
async def upload_dataset_file(request: Request):
    """
    Uploads a `.jsonl`, `.json`, `.csv`, or `.parquet` file into the confined Studio
    `datasets/` directory using a raw streamed body (no `python-multipart` dependency).
    """
    raw_name = request.headers.get("x-filename", "")
    safe_name = _sanitize_upload_filename(raw_name)
    content_length = request.headers.get("content-length")
    if content_length and content_length.isdigit() and int(content_length) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")

    root = _datasets_root()
    target = Path(validate_safe_path(str(root / safe_name), str(root)))
    tmp_path = root / f".{safe_name}.{uuid.uuid4().hex}.part"
    total_bytes = 0
    try:
        with tmp_path.open("wb") as fh:
            async for chunk in request.stream():
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                    )
                fh.write(chunk)
        if total_bytes == 0:
            raise HTTPException(status_code=400, detail="Uploaded dataset file is empty.")
        os.replace(tmp_path, target)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return {
        "filename": target.name,
        "path": str(target),
        "size_bytes": total_bytes,
        "extension": target.suffix.lower(),
    }


@router.delete("/datasets/uploaded/{filename}")
def delete_uploaded_dataset(filename: str):
    """Deletes a file inside the managed Studio `datasets/` workspace."""
    if "/" in filename or "\\" in filename or filename in (".", ".."):
        raise HTTPException(status_code=400, detail="Invalid filename.")
    root = _datasets_root()
    try:
        safe_path = Path(validate_safe_path(str(root / filename), str(root)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not safe_path.is_file():
        raise HTTPException(status_code=404, detail=f"Dataset '{filename}' not found.")
    safe_path.unlink()
    return {"deleted": True, "filename": filename}


@router.post("/datasets/template-preview")
def preview_dataset_template(req: TemplatePreviewRequest):
    """Renders dataset samples through an optional `{input}` / `{target}` prompt template safely."""
    try:
        samples = DatasetInspector.preview(
            source=req.source,
            explicit_input=req.input_column,
            explicit_target=req.target_column,
            limit=req.limit,
            split=req.split,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    rendered_samples: List[Dict[str, Any]] = []
    template_applied = False
    for row in samples:
        raw_input = str(row.get("raw_input", ""))
        target = str(row.get("target", ""))
        fallback = str(row.get("rendered_prompt", raw_input))
        rendered, applied = _render_safe_template(req.prompt_template, raw_input, target, fallback)
        template_applied = template_applied or applied
        rendered_samples.append(
            {
                "id": row.get("id", ""),
                "raw_input": raw_input,
                "target": target,
                "rendered_prompt": rendered,
            }
        )
    return {"template_applied": template_applied, "samples": rendered_samples}


@router.post("/datasets/sanity-check")
def run_baseline_sanity_check(req: BaselineSanityRequest):
    """
    Runs a 5-sample baseline sanity check against a model and dataset scorer before launching
    a full pruning job so formatting/scorer mismatches are caught early (#236).
    """
    mgr = JobManager()
    _ensure_no_active_job(mgr, None)
    if not _DEVICE_RE.match(req.device.strip().lower()):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported device '{req.device}'. Use auto, cpu, mps, or cuda[:index].",
        )

    try:
        inspection = DatasetInspector.inspect(
            source=req.source,
            explicit_input=req.input_column,
            explicit_target=req.target_column,
            split=req.split,
        )
        samples = DatasetInspector.preview(
            source=req.source,
            explicit_input=req.input_column,
            explicit_target=req.target_column,
            limit=req.sample_limit,
            split=req.split,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if (
        (req.scorer or "").strip().lower() in {"tool_call_accuracy", "needle_recall"}
        or inspection.proposed_scorer == "tool_call_accuracy"
        or req.source.strip().lower() == "long_context_retrieval"
    ):
        raise HTTPException(
            status_code=400,
            detail="Studio sanity check uses truncated previews. Evaluate tool calls and long-context retrieval via the native CLI or Python benchmark instead.",
        )

    if not samples:
        raise HTTPException(status_code=400, detail="Dataset returned zero samples to check.")

    scorer = req.scorer or getattr(inspection, "recommended_scorer", None) or inspection.task_type or "exact_match"
    results: List[Dict[str, Any]] = []
    correct_count = 0

    for idx, row in enumerate(samples):
        raw_input = str(row.get("raw_input", ""))
        expected = str(row.get("target", ""))
        fallback = str(row.get("rendered_prompt", raw_input))
        prompt, _ = _render_safe_template(req.prompt_template, raw_input, expected, fallback)
        try:
            predicted = _generate_sanity_prediction(
                model_id=req.model_id,
                prompt=prompt,
                max_new_tokens=req.max_new_tokens,
                device=req.device,
            )
            matched, note = _score_sanity_prediction(predicted, expected, scorer)
            if matched:
                correct_count += 1
            results.append(
                {
                    "id": str(row.get("id", idx)),
                    "prompt": prompt,
                    "expected": expected,
                    "predicted": str(sanitize_sensitive_data(predicted)),
                    "matched": matched,
                    "scorer_note": note,
                    "error": None,
                }
            )
        except SessionBusyError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except Exception as exc:
            results.append(
                {
                    "id": str(row.get("id", idx)),
                    "prompt": prompt,
                    "expected": expected,
                    "predicted": "",
                    "matched": False,
                    "scorer_note": "inference error",
                    "error": str(sanitize_sensitive_data(str(exc))),
                }
            )

    total = len(results)
    accuracy = round(correct_count / total, 4) if total else 0.0
    all_zero = correct_count == 0
    return {
        "model_id": req.model_id,
        "source": req.source,
        "scorer": scorer,
        "samples_checked": total,
        "correct_count": correct_count,
        "accuracy": accuracy,
        "all_zero_warning": all_zero,
        "warning": (
            "0 samples matched the expected target. Check your prompt template, input/target columns, or scorer before launching a pruning search."
            if all_zero
            else None
        ),
        "results": results,
    }
