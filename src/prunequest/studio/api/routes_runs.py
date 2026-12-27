"""
Runs management and real-time SSE streaming API routes for PruneQuest Studio.
"""

import asyncio
import json
import os
import shutil
import tarfile
import tempfile
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field
from prunequest.export.frontier import FrontierManager
from prunequest.runs import RunDetails, RunManager, RunSummary
from prunequest.studio.security import sanitize_sensitive_data, validate_safe_path
from prunequest.studio.workers import JobManager, JobConflictError, StudioJob
from prunequest.studio.workers.job_manager import ACTIVE_STATUSES

router = APIRouter(prefix="/api/v1/runs", tags=["runs"])

_STUDIO_META_FILENAME = ".studio_meta.json"
_ARTIFACT_DOWNLOAD_ALLOWLIST: Dict[str, tuple[list[str], str]] = {
    "resolved_config.yaml": (["resolved_config.yaml"], "application/x-yaml"),
    "history.csv": (["history.csv", "iterations_summary.csv", "reports/history.csv"], "text/csv"),
    "pareto_frontier.json": (["pareto_frontier.json", "reports/pareto_frontier.json"], "application/json"),
    "summary.md": (["reports/summary.md"], "text/markdown"),
}


def _read_studio_meta(run_dir: Path) -> Dict[str, Any]:
    meta_path = run_dir / _STUDIO_META_FILENAME
    if not meta_path.is_file():
        return {"display_name": None, "notes": "", "tags": [], "pinned": False}
    try:
        data = json.loads(meta_path.read_text(encoding="utf-8"))
        tags = data.get("tags") if isinstance(data.get("tags"), list) else []
        return {
            "display_name": data.get("display_name") or None,
            "notes": str(data.get("notes") or ""),
            "tags": [str(t).strip()[:32] for t in tags if str(t).strip()][:12],
            "pinned": bool(data.get("pinned", False)),
            "updated_at": data.get("updated_at"),
        }
    except (OSError, json.JSONDecodeError):
        return {"display_name": None, "notes": "", "tags": [], "pinned": False}


def _write_studio_meta(run_dir: Path, payload: Dict[str, Any]) -> Dict[str, Any]:
    meta_path = Path(validate_safe_path(str(run_dir / _STUDIO_META_FILENAME), str(run_dir)))
    tmp_path = run_dir / f".{_STUDIO_META_FILENAME}.{uuid.uuid4().hex}.tmp"
    payload = {**payload, "updated_at": datetime.now(timezone.utc).isoformat()}
    tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(tmp_path, meta_path)
    return payload


def _dir_size_bytes(path: Path) -> int:
    total = 0
    try:
        for root, _dirs, files in os.walk(path, followlinks=False):
            for name in files:
                fp = Path(root) / name
                try:
                    if not fp.is_symlink():
                        total += fp.stat().st_size
                except OSError:
                    continue
    except OSError:
        return 0
    return total


def _cleanup_temp_file(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _job_run_dir(job: StudioJob) -> Path:
    return Path(job.request_params["output_dir"]).resolve()


def _job_is_resumable(job: StudioJob, run_dir: Path) -> bool:
    return job.status == "interrupted" and (
        bool(job.request_params.get("model_id")) or (run_dir / "resolved_config.yaml").is_file()
    )


def _job_details(job: StudioJob, run_dir: Path) -> RunDetails:
    params = job.request_params
    result = job.result or {}
    original = result.get("original_params", 0)
    pruned = result.get("params_pruned", 0)
    return RunDetails(
        run_id=job.run_id,
        schema_version=1,
        model_id=params.get("model_id", "unknown"),
        strategy=result.get("strategy_used", params.get("strategy", "auto")),
        benchmark=params.get("benchmark", "gsm8k"),
        preset=params.get("preset", "balanced"),
        device=params.get("device", "auto"),
        status=job.status,
        resumable=False,
        retention_target_pct=float(params.get("retain", 0.99)) * 100,
        original_parameters=original,
        final_parameters=result.get("final_params", original),
        parameters_pruned=pruned,
        compression_pct=round(pruned / original * 100, 2) if original else 0.0,
        baseline_accuracy=result.get("baseline_accuracy", 0.0),
        final_accuracy=result.get("final_accuracy", 0.0),
        accuracy_retention_pct=result.get("accuracy_retention", 0.0) * 100,
        best_checkpoint=result.get("best_checkpoint"),
        reload_verified=result.get("reload_verified", False),
        elapsed_time_sec=result.get("elapsed_time_sec", 0.0),
        created_at=job.created_at,
        run_dir=str(run_dir),
        reports_dir=str(run_dir / "reports"),
    )


def _resolve_run(mgr: JobManager, run_id: str) -> tuple[Optional[Path], Optional[StudioJob]]:
    direct_job = mgr.get_job(run_id)
    if direct_job and direct_job.job_id == run_id:
        return _job_run_dir(direct_job), direct_job

    # A Studio job ID and the optimizer's artifact ID can differ.
    for job in sorted(mgr.list_jobs(), key=lambda item: item.created_at, reverse=True):
        run_dir = _job_run_dir(job)
        if job is direct_job:
            return run_dir, job
        summary = RunManager._parse_run_summary(str(run_dir))
        if summary and run_id in (summary.run_id, run_dir.name):
            return run_dir, job

    # Only resolve request IDs through the run catalog or a direct child
    # of the configured root. Known jobs may have a custom output path.
    root = Path(mgr.runs_root).resolve()
    if run_id and run_id not in (".", "..", ".studio-jobs") and "/" not in run_id and "\\" not in run_id:
        candidate = (root / run_id).resolve()
        if candidate.parent == root and candidate.is_dir():
            return candidate, None
    for summary in RunManager.list_runs(runs_root=str(root)):
        candidate = Path(summary.run_dir).resolve()
        if summary.run_id == run_id and candidate.parent == root:
            return candidate, None
    return None, None


@router.get("")
def list_runs(
    response: Response,
    status: Optional[str] = None,
    model: Optional[str] = None,
    q: Optional[str] = None,
    tag: Optional[str] = None,
    pinned_only: bool = False,
    sort: str = "newest",
    offset: int = Query(default=0, ge=0),
    limit: Optional[int] = Query(default=None, ge=1, le=500),
    include_total: bool = False,
):
    """Lists previous and active runs with filtering, annotations, sorting, and server-side pagination."""
    mgr = JobManager()
    root = Path(mgr.runs_root).resolve()
    by_dir = {}
    for summary in RunManager.list_runs(runs_root=str(root), sort=""):
        run_dir = Path(summary.run_dir).resolve()
        if run_dir.parent == root:
            by_dir[run_dir] = summary

    jobs_by_dir = {
        _job_run_dir(job): job
        for job in sorted(mgr.list_jobs(), key=lambda item: item.created_at)
    }
    for run_dir, job in jobs_by_dir.items():
        summary = by_dir.get(run_dir) or RunManager._parse_run_summary(str(run_dir))
        if summary is None:
            details = _job_details(job, run_dir)
            summary = RunSummary(
                run_id=details.run_id,
                model_id=details.model_id,
                strategy=details.strategy,
                benchmark=details.benchmark,
                status=details.status,
                compression_pct=details.compression_pct,
                accuracy_retention_pct=details.accuracy_retention_pct,
                best_checkpoint=details.best_checkpoint,
                created_at=details.created_at,
                resumable=details.resumable,
                run_dir=details.run_dir,
                retention_target_pct=details.retention_target_pct,
                baseline_accuracy=details.baseline_accuracy,
                zero_baseline=(details.original_parameters > 0 and details.baseline_accuracy <= 0),
            )
        summary.status = job.status
        summary.resumable = _job_is_resumable(job, run_dir)
        by_dir[run_dir] = summary

    runs = RunManager.select_runs(
        list(by_dir.values()), status=status, model=model, sort=sort, limit=None
    )
    enriched: List[Dict[str, Any]] = []
    q_norm = q.strip().lower() if q else ""
    tag_norm = tag.strip().lower() if tag else ""
    for r in runs:
        item = r.to_dict()
        meta = _read_studio_meta(Path(r.run_dir))
        item["display_name"] = meta["display_name"]
        item["notes"] = meta["notes"]
        item["tags"] = meta["tags"]
        item["pinned"] = meta["pinned"]
        if pinned_only and not item["pinned"]:
            continue
        if tag_norm and not any(t.lower() == tag_norm for t in item["tags"]):
            continue
        if q_norm:
            hay = " ".join(
                [
                    str(item.get("run_id") or ""),
                    str(item.get("display_name") or ""),
                    str(item.get("model_id") or ""),
                    str(item.get("benchmark") or ""),
                    str(item.get("notes") or ""),
                    " ".join(item["tags"]),
                ]
            ).lower()
            if q_norm not in hay:
                continue
        enriched.append(item)

    total = len(enriched)
    page = enriched[offset:]
    if limit is not None:
        page = page[:limit]
    response.headers["X-Total-Count"] = str(total)
    if include_total:
        return {"items": page, "total": total, "offset": offset, "limit": limit}
    return page


class BulkDeleteRequest(BaseModel):
    run_ids: List[str] = Field(..., min_length=1, max_length=200)
    dry_run: bool = True


@router.post("/bulk-delete")
def bulk_delete_runs(req: BulkDeleteRequest):
    """Previews disk reclaim (`dry_run=true`) or deletes inactive runs in bulk (#238)."""
    mgr = JobManager()
    root = Path(mgr.runs_root).resolve()
    deletable: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    reclaim_bytes = 0

    for rid in dict.fromkeys(req.run_ids):
        run_dir, job = _resolve_run(mgr, rid)
        if job is not None and job.status in ACTIVE_STATUSES:
            skipped.append({"run_id": rid, "reason": f"active ({job.status})"})
            continue
        if run_dir is None or not run_dir.is_dir():
            skipped.append({"run_id": rid, "reason": "not found"})
            continue
        resolved_dir = run_dir.resolve()
        if resolved_dir.parent != root:
            skipped.append({"run_id": rid, "reason": "outside runs root"})
            continue
        size = _dir_size_bytes(resolved_dir)
        if not req.dry_run:
            try:
                mgr.remove_job(job.job_id if job is not None else rid, run_dir=resolved_dir)
            except JobConflictError as exc:
                skipped.append({"run_id": rid, "reason": str(exc)})
                continue
            shutil.rmtree(resolved_dir)
        reclaim_bytes += size
        deletable.append({"run_id": rid, "size_bytes": size, "size_mb": round(size / (1024 * 1024), 2)})

    return {
        "dry_run": req.dry_run,
        "deletable": deletable,
        "skipped": skipped,
        "reclaim_bytes": reclaim_bytes,
        "reclaim_mb": round(reclaim_bytes / (1024 * 1024), 2),
        "deleted_count": 0 if req.dry_run else len(deletable),
    }


@router.get("/compare")
def compare_runs(run_a: str = Query(...), run_b: str = Query(...)):
    """Compares metrics, compression, and retention between two runs."""
    mgr = JobManager()
    try:
        path_a, job_a = _resolve_run(mgr, run_a)
        path_b, job_b = _resolve_run(mgr, run_b)
        if path_a is None or path_b is None:
            raise FileNotFoundError("Could not locate both run directories.")
        comp = RunManager.compare_runs(str(path_a), str(path_b))
        for run, job in ((comp.run_a, job_a), (comp.run_b, job_b)):
            if job:
                run.status = job.status
        return comp.to_dict()
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{run_id}")
def get_run(run_id: str):
    """Returns detailed metrics, manifest metadata, and execution history for a run."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    if job and not RunManager._parse_run_summary(str(run_dir)):
        details = _job_details(job, run_dir)
    else:
        try:
            details = RunManager.get_run(str(run_dir))
        except (OSError, TypeError, ValueError) as e:
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found: {e}")
    data = details.to_dict()
    if run_dir.is_dir():
        meta = _read_studio_meta(run_dir)
        data.update(
            display_name=meta["display_name"],
            notes=meta["notes"],
            tags=meta["tags"],
            pinned=meta["pinned"],
        )
    if job:
        with job._lock:
            data.update(
                status=job.status,
                resumable=_job_is_resumable(job, run_dir),
                progress=dict(job.progress),
                error=job.error,
            )
    return data


class RunMetadataUpdateRequest(BaseModel):
    display_name: Optional[str] = Field(default=None, max_length=120)
    notes: Optional[str] = Field(default=None, max_length=4000)
    tags: Optional[List[str]] = Field(default=None, max_length=12)
    pinned: Optional[bool] = None


@router.patch("/{run_id}/metadata")
def update_run_metadata(run_id: str, req: RunMetadataUpdateRequest):
    """Updates Studio display label, notes, tags, and pin state without mutating manifest.json."""
    run_dir, _ = _resolve_run(JobManager(), run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    current = _read_studio_meta(run_dir)
    if req.display_name is not None:
        current["display_name"] = req.display_name.strip() or None
    if req.notes is not None:
        current["notes"] = req.notes.strip()
    if req.tags is not None:
        cleaned_tags = list(dict.fromkeys(t.strip()[:32] for t in req.tags if t.strip()))[:12]
        current["tags"] = cleaned_tags
    if req.pinned is not None:
        current["pinned"] = bool(req.pinned)
    saved = _write_studio_meta(run_dir, current)
    return {"run_id": run_id, **saved}


@router.get("/{run_id}/artifacts/download")
def download_run_artifact(run_id: str, name: str = Query(...)):
    """Downloads an allowlisted run artifact (`resolved_config.yaml`, `history.csv`, `pareto_frontier.json`, `summary.md`)."""
    spec = _ARTIFACT_DOWNLOAD_ALLOWLIST.get(name)
    if spec is None:
        allowed = ", ".join(sorted(_ARTIFACT_DOWNLOAD_ALLOWLIST))
        raise HTTPException(status_code=400, detail=f"Unsupported artifact '{name}'. Allowed: {allowed}")
    run_dir, _ = _resolve_run(JobManager(), run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    rel_paths, media_type = spec
    for rel in rel_paths:
        candidate = Path(validate_safe_path(str(run_dir / rel), str(run_dir)))
        if candidate.is_file():
            safe_dl_name = f"{run_id}_{name}".replace("/", "_").replace("\\", "_")
            return FileResponse(path=str(candidate), media_type=media_type, filename=safe_dl_name)
    raise HTTPException(status_code=404, detail=f"Artifact '{name}' not found for run '{run_id}'.")


@router.get("/{run_id}/checkpoint/archive")
def download_checkpoint_archive(
    run_id: str,
    background_tasks: BackgroundTasks,
    format: Literal["zip", "tar.gz"] = Query(default="tar.gz"),
):
    """Exports the run's best checkpoint directory as a downloadable `.tar.gz` or `.zip` archive."""
    mgr = JobManager()
    run_dir, _ = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    details = RunManager.get_run(str(run_dir))
    if not details or not details.best_checkpoint:
        raise HTTPException(status_code=404, detail="No best checkpoint recorded for this run.")
    ckpt_dir = Path(details.best_checkpoint).expanduser().resolve()
    root = Path(mgr.runs_root).expanduser().resolve()
    if not (ckpt_dir.is_relative_to(run_dir.resolve()) or ckpt_dir.is_relative_to(root)):
        raise HTTPException(status_code=400, detail="Checkpoint escapes authorized directory.")
    if not ckpt_dir.is_dir():
        raise HTTPException(status_code=404, detail="Checkpoint directory not found on disk.")

    suffix = ".zip" if format == "zip" else ".tar.gz"
    media_type = "application/zip" if format == "zip" else "application/gzip"
    tmp_fd, tmp_path = tempfile.mkstemp(prefix="prunequest_ckpt_", suffix=suffix)
    os.close(tmp_fd)
    try:
        if format == "zip":
            with zipfile.ZipFile(tmp_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for dirpath, _dirnames, filenames in os.walk(ckpt_dir, followlinks=False):
                    for fname in filenames:
                        fp = Path(dirpath) / fname
                        if fp.is_symlink():
                            continue
                        zf.write(fp, arcname=str(fp.relative_to(ckpt_dir)))
        else:
            with tarfile.open(tmp_path, "w:gz") as tf:
                for dirpath, _dirnames, filenames in os.walk(ckpt_dir, followlinks=False):
                    for fname in filenames:
                        fp = Path(dirpath) / fname
                        if fp.is_symlink():
                            continue
                        tf.add(fp, arcname=str(fp.relative_to(ckpt_dir)))
    except Exception as exc:
        _cleanup_temp_file(tmp_path)
        raise HTTPException(status_code=500, detail=str(sanitize_sensitive_data(str(exc)))) from exc

    background_tasks.add_task(_cleanup_temp_file, tmp_path)
    dl_name = f"{run_id}_checkpoint{suffix}".replace("/", "_").replace("\\", "_")
    return FileResponse(path=tmp_path, media_type=media_type, filename=dl_name)


@router.get("/{run_id}/clone-config")
def get_run_clone_config(run_id: str):
    """Returns StartOptimizationRequest-compatible fields cloned from an existing run."""
    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if run_dir is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    config: Dict[str, Any] = {}
    if run_dir.is_dir():
        cfg_path = run_dir / "resolved_config.yaml"
        if cfg_path.is_file():
            try:
                loaded = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
                if isinstance(loaded, dict):
                    model_sec = loaded.get("model") if isinstance(loaded.get("model"), dict) else {}
                    bench_sec = loaded.get("benchmark") if isinstance(loaded.get("benchmark"), dict) else {}
                    ds_sec = loaded.get("dataset") if isinstance(loaded.get("dataset"), dict) else {}
                    opt_sec = loaded.get("optimization") if isinstance(loaded.get("optimization"), dict) else {}
                    if model_sec.get("model_id"):
                        config["model_id"] = model_sec["model_id"]
                    if bench_sec.get("name"):
                        config["benchmark"] = bench_sec["name"]
                    if ds_sec.get("source"):
                        config["dataset"] = ds_sec["source"]
                    if opt_sec.get("preset"):
                        config["preset"] = opt_sec["preset"]
                    if opt_sec.get("strategy"):
                        config["strategy"] = opt_sec["strategy"]
                    if opt_sec.get("retention_target") is not None:
                        config["retain"] = float(opt_sec["retention_target"])
            except (OSError, yaml.YAMLError, ValueError, TypeError):
                pass
        try:
            details = RunManager.get_run(str(run_dir))
            config.setdefault("model_id", details.model_id)
            config.setdefault("benchmark", details.benchmark)
            config.setdefault("strategy", details.strategy)
            config.setdefault("preset", details.preset)
            config.setdefault("device", details.device)
            if details.retention_target_pct > 0:
                config.setdefault("retain", round(details.retention_target_pct / 100.0, 4))
        except Exception:
            pass

    if job and job.request_params:
        for key in ("model_id", "benchmark", "dataset", "input_column", "target_column", "retain", "preset", "strategy", "device", "calibration_dataset", "metric", "split", "model_revision"):
            if job.request_params.get(key) is not None:
                config[key] = job.request_params[key]

    return {"source_run_id": run_id, "config": sanitize_sensitive_data(config)}


@router.get("/{run_id}/report")
def get_run_report(run_id: str):
    """Retrieves generated Markdown summary report if present."""
    try:
        run_dir, _ = _resolve_run(JobManager(), run_id)
        if run_dir is None:
            raise FileNotFoundError(f"Could not locate run directory for: '{run_id}'")
        summary_path = run_dir / "reports" / "summary.md"
        if not summary_path.is_file():
            raise HTTPException(status_code=404, detail="Summary report not found for this run.")
        content = summary_path.read_text(encoding="utf-8")
        return {"run_id": run_id, "summary_markdown": content}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{run_id}/artifacts")
def get_run_artifacts(run_id: str):
    """Retrieves inspectable run artifacts (resolved_config.yaml, history.csv, pareto_frontier.json)."""
    run_dir, _ = _resolve_run(JobManager(), run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    def _read_optional(rel_paths: list[str]) -> Optional[str]:
        for rel in rel_paths:
            candidate = run_dir / rel
            if candidate.is_file():
                return candidate.read_text(encoding="utf-8")
        return None

    return {
        "run_id": run_id,
        "resolved_config_yaml": _read_optional(["resolved_config.yaml"]),
        "history_csv": _read_optional(["history.csv", "iterations_summary.csv", "reports/history.csv"]),
        "pareto_frontier_json": _read_optional(["pareto_frontier.json", "reports/pareto_frontier.json"]),
    }


@router.delete("/{run_id}")
def delete_run(run_id: str):
    """Deletes a completed/failed/interrupted run directory and its Studio job record."""
    import shutil

    mgr = JobManager()
    run_dir, job = _resolve_run(mgr, run_id)
    if job is not None and job.status in ACTIVE_STATUSES:
        raise HTTPException(status_code=409, detail=f"Cannot delete active run '{run_id}' (status={job.status}).")
    if run_dir is None or not run_dir.is_dir():
        if job is not None:
            try:
                mgr.remove_job(job.job_id, run_dir=run_dir)
            except JobConflictError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            return {"status": "deleted", "run_id": run_id}
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    try:
        # Remove job record(s) first so an active race rejects before deleting disk artifacts.
        mgr.remove_job(job.job_id if job is not None else run_id, run_dir=run_dir)
    except JobConflictError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    shutil.rmtree(run_dir)
    return {"status": "deleted", "run_id": run_id}


class FrontierExportRequest(BaseModel):
    iteration_id: str
    output_dir: Optional[str] = None
    validate_checkpoint: bool = True


@router.get("/{run_id}/frontier")
def get_run_frontier(run_id: str):
    """Lists Pareto frontier checkpoints and their artifact availability (#81)."""
    run_dir, _ = _resolve_run(JobManager(), run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    return {"run_id": run_id, "frontier": FrontierManager.list_frontier(str(run_dir))}


@router.post("/{run_id}/frontier/export")
def export_run_frontier(run_id: str, req: FrontierExportRequest):
    """Exports a chosen checkpoint from the Pareto frontier after verification (#81)."""
    mgr = JobManager()
    run_dir, _ = _resolve_run(mgr, run_id)
    if run_dir is None or not run_dir.is_dir():
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
    target_dir = req.output_dir or str(run_dir / "exports" / req.iteration_id)

    def _check_path(path: str) -> str:
        # A Studio job can have a custom output path, so its run may be outside runs_root.
        try:
            return validate_safe_path(path, str(run_dir))
        except ValueError:
            return validate_safe_path(path, mgr.runs_root)

    try:
        return FrontierManager.export_frontier_checkpoint(
            str(run_dir),
            iteration_id=req.iteration_id,
            output_dir=target_dir,
            validate=req.validate_checkpoint,
            check_path=_check_path,
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.post("/{run_id}/cancel")
def cancel_run(run_id: str):
    """Requests safe cancellation of an active optimization run."""
    mgr = JobManager()
    _, job = _resolve_run(mgr, run_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"No active job found for '{run_id}'.")
    if mgr.cancel_job(job.job_id):
        return {"status": "cancelling", "run_id": run_id, "message": "Cancellation requested."}
    with job._lock:
        if job.status == "cancelling":
            return {"status": "cancelling", "run_id": run_id, "message": "Cancellation already requested."}
    raise HTTPException(status_code=404, detail=f"No active job found for '{run_id}'.")


@router.post("/{run_id}/resume")
def resume_run(run_id: str):
    """Safely resumes an interrupted run from its last valid checkpoint."""
    mgr = JobManager()
    try:
        run_dir, previous_job = _resolve_run(mgr, run_id)
        if run_dir is None or (previous_job is None and not run_dir.is_dir()):
            raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")
        details = RunManager.get_run(str(run_dir)) if run_dir.is_dir() else None
        status = previous_job.status if previous_job else details.status
        if status != "interrupted":
            raise HTTPException(status_code=409, detail=f"Only interrupted runs can be resumed (status: {status}).")

        cfg_path = run_dir / "resolved_config.yaml"
        params = dict(previous_job.request_params) if previous_job else {}
        if not cfg_path.is_file() and not params.get("model_id"):
            raise HTTPException(
                status_code=409,
                detail="Cannot resume this run without resolved_config.yaml or its saved Studio request.",
            )

        metadata = details.metadata if details else {}
        if details and not params:
            params = {
                "model_id": details.model_id,
                "benchmark": details.benchmark,
                "retain": details.retention_target_pct / 100.0,
                "preset": details.preset,
                "strategy": details.strategy,
                "device": details.device,
            }
            dataset = metadata.get("dataset")
            if isinstance(dataset, dict) and dataset.get("source"):
                params["dataset"] = dataset["source"]

        for key in ("strategy", "device", "preset"):
            if metadata.get(key):
                params[key] = metadata[key]
        if metadata.get("retention_target") is not None:
            params["retain"] = metadata["retention_target"]

        summary = RunManager._parse_run_summary(str(run_dir))
        canonical_id = previous_job.run_id if previous_job else details.run_id
        if summary:
            canonical_id = summary.run_id
        params.update(output_dir=str(run_dir), config=str(cfg_path) if cfg_path.is_file() else None)
        job = mgr.start_job(params, resume_run_id=canonical_id)
        return {
            "job_id": job.job_id,
            "run_id": job.run_id,
            "status": job.status,
            "message": f"Successfully resumed run '{run_id}'.",
        }
    except JobConflictError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@router.get("/{run_id}/events")
async def stream_events(
    run_id: str,
    request: Request,
    last_event_id: Optional[int] = Query(None),
):
    """
    Server-Sent Events (SSE) streaming endpoint.
    Streams real-time events and replays missed events based on Last-Event-ID.
    """
    mgr = JobManager()
    run_dir, active_job = _resolve_run(mgr, run_id)
    if run_dir is None and active_job is None:
        raise HTTPException(status_code=404, detail=f"Run '{run_id}' not found.")

    # Resolve starting event ID
    header_last_id = request.headers.get("last-event-id")
    if header_last_id and header_last_id.isdigit():
        start_id = int(header_last_id)
    elif last_event_id is not None:
        start_id = last_event_id
    else:
        start_id = 0

    async def event_generator():
        q: Optional[asyncio.Queue] = None
        if active_job and active_job.status in ("pending", "running", "cancelling"):
            q = asyncio.Queue()
            active_job.add_listener(q)

        try:
            # 1. Replay historical events AFTER subscribing so no live event is missed
            historical_events = []
            if run_dir is not None and (not active_job or active_job.recovered):
                try:
                    historical_events = RunManager.get_run_logs(str(run_dir))
                except OSError:
                    pass
            if not historical_events and active_job:
                with active_job._lock:
                    historical_events = list(active_job.events)

            event_counter = 0
            seen_sequences: set[int] = set()
            for ev in historical_events:
                event_counter += 1
                if getattr(ev, "sequence", None) is not None:
                    seen_sequences.add(ev.sequence)
                if event_counter > start_id:
                    data_str = json.dumps(ev.to_dict())
                    yield f"id: {event_counter}\nevent: message\ndata: {data_str}\n\n"

            # 2. Drain & stream live events, deduplicating anything already replayed
            if q is not None and active_job is not None:
                while active_job.status in ("pending", "running", "cancelling") or not q.empty():
                    if await request.is_disconnected():
                        break

                    try:
                        ev = await asyncio.wait_for(q.get(), timeout=2.0)
                        seq = getattr(ev, "sequence", None)
                        if seq is not None and seq in seen_sequences:
                            continue
                        if seq is not None:
                            seen_sequences.add(seq)
                        event_counter += 1
                        data_str = json.dumps(ev.to_dict())
                        yield f"id: {event_counter}\nevent: message\ndata: {data_str}\n\n"
                    except asyncio.TimeoutError:
                        yield ": ping\n\n"

            # 3. Final completion event
            yield f"id: {event_counter + 1}\nevent: end\ndata: {{\"status\": \"stream_ended\"}}\n\n"
        finally:
            if q is not None and active_job is not None:
                active_job.remove_listener(q)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
