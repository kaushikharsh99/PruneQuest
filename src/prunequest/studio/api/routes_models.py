"""
Model discovery, live Hugging Face Hub search, local cache browser, and disk
cleanup API routes for PruneQuest Studio (#237).
"""

import json
import os
import shutil
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel

from prunequest.models.discovery import CapabilityLevel, ModelInspector
from prunequest.orchestrator.model_size import count_model_parameters
from prunequest.orchestrator.recipes import list_recipes
from prunequest.orchestrator.strategy import StrategyResolver
from prunequest.runs import RunManager
from prunequest.studio.schemas import ModelInspectRequest, ModelInspectResponse
from prunequest.studio.security import sanitize_sensitive_data, validate_safe_path
from prunequest.studio.workers import JobManager

router = APIRouter(prefix="/api/v1/models", tags=["models"])

_SUPPORTED_FAMILIES: Dict[str, tuple[str, ...]] = {
    "Qwen2": ("qwen2", "qwen2.5", "qwen"),
    "Llama": ("llama", "codellama"),
    "Mistral": ("mistral", "mixtral"),
    "Gemma": ("gemma", "gemma2"),
    "Phi": ("phi-2", "phi-3", "phi3", "phi4", "phi"),
}
_INTERMEDIATE_DIR_PREFIXES = ("iter_", "candidate_", "checkpoint-", "tmp_")
_ACTIVE_STATUSES = ("pending", "queued", "running", "cancelling")

POPULAR_MODELS: List[Dict[str, Any]] = [
    {
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "name": "Qwen 2.5 0.5B Instruct",
        "family": "Qwen2",
        "params": "0.49B",
        "min_vram_gb": 3.0,
        "recommended": True,
    },
    {
        "model_id": "Qwen/Qwen2.5-Math-1.5B-Instruct",
        "name": "Qwen 2.5 Math 1.5B Instruct",
        "family": "Qwen2",
        "params": "1.54B",
        "min_vram_gb": 4.5,
        "recommended": True,
    },
    {
        "model_id": "meta-llama/Llama-3.2-1B-Instruct",
        "name": "Llama 3.2 1B Instruct",
        "family": "Llama",
        "params": "1.23B",
        "min_vram_gb": 4.0,
        "recommended": True,
    },
    {
        "model_id": "meta-llama/Llama-3.2-3B-Instruct",
        "name": "Llama 3.2 3B Instruct",
        "family": "Llama",
        "params": "3.21B",
        "min_vram_gb": 7.5,
        "recommended": False,
    },
    {
        "model_id": "mistralai/Mistral-7B-v0.1",
        "name": "Mistral 7B v0.1",
        "family": "Mistral",
        "params": "7.24B",
        "min_vram_gb": 14.0,
        "recommended": False,
    },
]


@router.get("/popular")
def get_popular_models():
    """Returns curated list of popular verified models."""
    return POPULAR_MODELS


@router.get("/recipes")
def get_recipes(
    family: Optional[str] = None,
    max_vram_gb: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Returns curated ready-to-run optimization recipes."""
    return [r.to_dict() for r in list_recipes(family=family, max_vram_gb=max_vram_gb)]


@router.get("/strategy-support")
def get_strategy_support() -> dict[str, list[str]]:
    """Return the model families admitted by each pruning strategy."""
    flap = StrategyResolver.FLAP_SUPPORTED_TYPES
    block = StrategyResolver.BLOCK_SUPPORTED_TYPES
    return {
        "auto": sorted(flap | block),
        "joint": sorted(flap & block),
        "flap": sorted(flap),
        "block": sorted(block),
    }


@router.post("/inspect", response_model=ModelInspectResponse)
def inspect_model(req: ModelInspectRequest):
    """
    Inspects model architecture, parameters, and compatibility without downloading weights.
    """
    revision = req.revision.strip() if req.revision else None
    try:
        report = ModelInspector.inspect(req.model_id, revision=revision or None)
        desc = report.descriptor
        raw_cfg = desc.raw_config or {}

        # Parameter approximation
        num_layers = desc.num_hidden_layers
        hidden_size = desc.hidden_size
        intermediate_size = raw_cfg.get("intermediate_size") or (hidden_size * 4 if hidden_size else None)
        vocab_size = desc.vocab_size

        estimated_params = None
        if desc.model_type != "unknown" and isinstance(raw_cfg, dict):
            try:
                estimated_params = count_model_parameters(desc.model_type, raw_cfg)
            except (KeyError, TypeError, ValueError):
                if num_layers and hidden_size and vocab_size:
                    # Fallback transformer formula for architectures outside AutoModelForCausalLM
                    layer_params = 4 * (hidden_size ** 2) + (
                        3 * hidden_size * intermediate_size if intermediate_size else 8 * hidden_size ** 2
                    )
                    estimated_params = vocab_size * hidden_size + num_layers * layer_params

        weights_gb = round(estimated_params * 2 / 1024**3, 2) if estimated_params else None
        is_supported = report.capability_level in (
            CapabilityLevel.LEVEL_2_EXPERIMENTAL_PRUNING,
            CapabilityLevel.LEVEL_3_VERIFIED_PRUNING,
        )

        recommendation = None
        if not is_supported:
            recommendation = (
                f"Model architecture '{desc.model_type}' is assessed at capability {report.capability_level.name}. "
                "Supported families include Qwen2/2.5, Llama-2/3, Mistral, Gemma, and Phi."
            )

        return ModelInspectResponse(
            model_id=req.model_id,
            revision=revision or None,
            supported=is_supported,
            architecture=desc.model_type,
            tier=report.capability_level.name,
            num_layers=num_layers,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_heads=desc.num_attention_heads,
            estimated_params=estimated_params,
            estimated_weights_gb=weights_gb,
            recommendations=recommendation,
            error=report.notes[0] if desc.model_type == "unknown" and report.notes else None,
        )
    except Exception as e:
        return ModelInspectResponse(
            model_id=req.model_id,
            revision=revision or None,
            supported=False,
            architecture="unknown",
            tier="LEVEL_0_UNSUPPORTED",
            error=str(e),
            recommendations=f"Could not inspect model config: {e}. Check that model ID is correct and accessible.",
        )


def _infer_family(model_id: str, tags: Optional[List[str]] = None) -> tuple[Optional[str], bool]:
    haystack = " ".join([model_id.lower(), *(str(t).lower() for t in (tags or []))])
    for family, keywords in _SUPPORTED_FAMILIES.items():
        if any(kw in haystack for kw in keywords):
            return family, True
    return None, False


def _fetch_hf_hub_models(query: str, limit: int) -> List[Dict[str, Any]]:
    """Queries the official Hugging Face Hub models endpoint using stdlib urllib."""
    params = urllib.parse.urlencode(
        {
            "search": query,
            "filter": "text-generation",
            "sort": "downloads",
            "direction": "-1",
            "limit": max(1, min(50, limit)),
        }
    )
    url = f"https://huggingface.co/api/models?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "PruneQuest-Studio"})
    with urllib.request.urlopen(req, timeout=8.0) as resp:  # noqa: S310 - fixed HTTPS Hugging Face URL
        payload = json.loads(resp.read().decode("utf-8"))
    return payload if isinstance(payload, list) else []


def _hf_cache_dir() -> Path:
    explicit = os.environ.get("HF_HUB_CACHE") or os.environ.get("HUGGINGFACE_HUB_CACHE")
    if explicit:
        return Path(explicit).expanduser().resolve()
    hf_home = os.environ.get("HF_HOME")
    if hf_home:
        return (Path(hf_home).expanduser() / "hub").resolve()
    return (Path.home() / ".cache" / "huggingface" / "hub").resolve()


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


def _repo_id_from_cache_dir(dir_name: str) -> str:
    if dir_name.startswith("models--"):
        parts = dir_name[len("models--") :].split("--")
        return "/".join(parts)
    return dir_name


@router.get("/hub-search")
def search_hf_hub_models(
    q: str = Query(default="", max_length=120),
    family: Optional[str] = Query(default=None, max_length=32),
    limit: int = Query(default=12, ge=1, le=30),
):
    """Searches Hugging Face Hub text-generation models with architecture compatibility badges."""
    clean_query = q.strip()
    clean_family = family.strip().lower() if family else None
    fetch_limit = min(40, limit * 2) if clean_family else limit
    try:
        raw_items = _fetch_hf_hub_models(clean_query, fetch_limit)
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
        return {
            "query": clean_query,
            "family": clean_family,
            "online": False,
            "results": [],
            "error": str(sanitize_sensitive_data(str(exc))),
        }

    results: List[Dict[str, Any]] = []
    for item in raw_items:
        model_id = str(item.get("id") or item.get("modelId") or "").strip()
        if not model_id:
            continue
        tags = item.get("tags") if isinstance(item.get("tags"), list) else []
        inferred_family, compatible = _infer_family(model_id, tags)
        if clean_family and (inferred_family is None or inferred_family.lower() != clean_family):
            continue
        results.append(
            {
                "model_id": model_id,
                "family": inferred_family or "Other",
                "compatible": compatible,
                "compatibility_badge": f"Compatible · {inferred_family}" if compatible else "Experimental / Unverified",
                "downloads": int(item.get("downloads") or 0),
                "likes": int(item.get("likes") or 0),
                "pipeline_tag": item.get("pipeline_tag"),
                "gated": bool(item.get("gated", False)),
            }
        )
        if len(results) >= limit:
            break

    return {
        "query": clean_query,
        "family": clean_family,
        "online": True,
        "results": results,
        "error": None,
    }


@router.get("/cache")
def list_local_model_cache():
    """Reports disk usage for local Hugging Face model cache and removable `runs/` intermediates."""
    mgr = JobManager()
    cache_root = _hf_cache_dir()
    hf_models: List[Dict[str, Any]] = []
    hf_total = 0

    if cache_root.is_dir():
        for entry in sorted(cache_root.iterdir(), key=lambda p: p.name):
            if not entry.is_dir() or not entry.name.startswith("models--"):
                continue
            size = _dir_size_bytes(entry)
            hf_total += size
            snapshots_dir = entry / "snapshots"
            revisions = len(list(snapshots_dir.iterdir())) if snapshots_dir.is_dir() else 0
            hf_models.append(
                {
                    "dir_name": entry.name,
                    "repo_id": _repo_id_from_cache_dir(entry.name),
                    "path": str(entry.resolve()),
                    "size_bytes": size,
                    "size_mb": round(size / (1024 * 1024), 1),
                    "revisions_count": revisions,
                }
            )

    runs_root = Path(mgr.runs_root).expanduser().resolve()
    active_job = mgr.get_active_job()
    active_run_id = active_job.run_id if active_job and active_job.status in _ACTIVE_STATUSES else None
    intermediates: List[Dict[str, Any]] = []
    inter_total = 0

    if runs_root.is_dir():
        for run_dir in sorted(runs_root.iterdir(), key=lambda p: p.name):
            if not run_dir.is_dir() or run_dir.name.startswith("."):
                continue
            details = None
            try:
                details = RunManager.get_run(str(run_dir))
            except Exception:
                details = None
            best_ckpt = Path(details.best_checkpoint).expanduser().resolve() if (details and details.best_checkpoint) else None
            canonical_run_id = details.run_id if details else run_dir.name
            is_active = bool(active_run_id and active_run_id in (canonical_run_id, run_dir.name))
            for child in sorted(run_dir.iterdir(), key=lambda p: p.name):
                if not child.is_dir():
                    continue
                if not child.name.startswith(_INTERMEDIATE_DIR_PREFIXES):
                    continue
                if best_ckpt is not None and child.resolve() == best_ckpt:
                    continue
                size = _dir_size_bytes(child)
                inter_total += size
                intermediates.append(
                    {
                        "run_id": run_dir.name,
                        "name": child.name,
                        "path": str(child.resolve()),
                        "size_bytes": size,
                        "size_mb": round(size / (1024 * 1024), 1),
                        "is_active_run": is_active,
                    }
                )

    free_target = runs_root if runs_root.exists() else Path.home()
    free_disk_gb = round(shutil.disk_usage(free_target).free / (1024**3), 2)
    return {
        "hf_cache_dir": str(cache_root),
        "hf_models": hf_models,
        "hf_cache_total_bytes": hf_total,
        "hf_cache_total_mb": round(hf_total / (1024 * 1024), 1),
        "runs_intermediates": intermediates,
        "runs_intermediate_total_bytes": inter_total,
        "runs_intermediate_total_mb": round(inter_total / (1024 * 1024), 1),
        "free_disk_gb": free_disk_gb,
    }


class CacheDeleteRequest(BaseModel):
    kind: Literal["hf_cache", "run_intermediate"]
    id: str
    run_id: Optional[str] = None
    confirm: bool = False


@router.post("/cache/delete")
def delete_cached_model_or_intermediate(req: CacheDeleteRequest):
    """Safely removes a cached HF model directory or non-best intermediate run checkpoint."""
    if not req.confirm:
        raise HTTPException(
            status_code=400,
            detail="Explicit confirmation (confirm=true) is required before deleting cached files.",
        )
    if "/" in req.id or "\\" in req.id or req.id in ("", ".", ".."):
        raise HTTPException(status_code=400, detail="Invalid cache item identifier.")

    mgr = JobManager()
    if req.kind == "hf_cache":
        if not req.id.startswith("models--"):
            raise HTTPException(status_code=400, detail="Only 'models--*' cache entries can be removed.")
        cache_root = _hf_cache_dir()
        try:
            target = Path(validate_safe_path(str(cache_root / req.id), str(cache_root)))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if not target.is_dir():
            raise HTTPException(status_code=404, detail=f"Cached model '{req.id}' not found.")
        freed = _dir_size_bytes(target)
        shutil.rmtree(target)
        return {"deleted": True, "kind": req.kind, "id": req.id, "freed_bytes": freed, "path": str(target)}

    # run_intermediate
    if not req.run_id or "/" in req.run_id or "\\" in req.run_id or req.run_id in (".", ".."):
        raise HTTPException(status_code=400, detail="A valid run_id is required to remove an intermediate checkpoint.")
    if not req.id.startswith(_INTERMEDIATE_DIR_PREFIXES):
        raise HTTPException(
            status_code=400,
            detail="Only intermediate checkpoint directories (iter_*, candidate_*, checkpoint-*, tmp_*) can be removed here.",
        )

    active_job = mgr.get_active_job()
    if active_job and active_job.status in _ACTIVE_STATUSES and active_job.run_id == req.run_id:
        raise HTTPException(status_code=409, detail=f"Cannot delete checkpoints from active run '{req.run_id}'.")

    runs_root = Path(mgr.runs_root).expanduser().resolve()
    try:
        run_dir = Path(validate_safe_path(str(runs_root / req.run_id), str(runs_root)))
        target = Path(validate_safe_path(str(run_dir / req.id), str(run_dir)))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Intermediate checkpoint '{req.id}' not found in '{req.run_id}'.")

    details = None
    try:
        details = RunManager.get_run(str(run_dir))
    except Exception:
        details = None
    if details and details.best_checkpoint and Path(details.best_checkpoint).expanduser().resolve() == target.resolve():
        raise HTTPException(status_code=400, detail="Refusing to delete the run's recorded best checkpoint.")

    freed = _dir_size_bytes(target)
    shutil.rmtree(target)
    return {"deleted": True, "kind": req.kind, "id": req.id, "run_id": req.run_id, "freed_bytes": freed, "path": str(target)}
