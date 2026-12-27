"""
System, health, and environment diagnostics API routes for PruneQuest Studio (#240).
"""

from __future__ import annotations

import importlib.util
import json
import os
import platform
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from fastapi import APIRouter, Query

from prunequest import __version__
from prunequest.orchestrator.hardware import HardwareInspector
from prunequest.studio.schemas import HfAuthStatus, OptionalExtraStatus, SystemInfoResponse
from prunequest.studio.security.middleware import parse_proxy_hosts
from prunequest.studio.tunnel import find_cloudflared
from prunequest.studio.workers import JobManager

router = APIRouter(prefix="/api/v1", tags=["system"])


def _has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _detect_gpu_driver_version() -> Optional[str]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return None
    try:
        out = subprocess.check_output(
            [nvidia_smi, "--query-gpu=driver_version", "--format=csv,noheader"],
            text=True,
            timeout=1.5,
            stderr=subprocess.DEVNULL,
        )
        first = out.strip().splitlines()[0].strip() if out.strip() else ""
        return first or None
    except (OSError, subprocess.SubprocessError):
        return None


def _detect_optional_extras() -> Dict[str, OptionalExtraStatus]:
    has_eval = _has_module("lm_eval")
    has_recovery = _has_module("peft")
    has_bnb = _has_module("bitsandbytes")
    has_gguf = bool(os.environ.get("PRUNEQUEST_GGUF_CONVERTER") or shutil.which("convert_hf_to_gguf.py"))
    return {
        "eval": OptionalExtraStatus(
            installed=has_eval,
            details="lm-eval harness available" if has_eval else "lm_eval not installed",
            install_command='pip install -e ".[eval]"',
        ),
        "recovery": OptionalExtraStatus(
            installed=has_recovery,
            details="PEFT/LoRA recovery available" if has_recovery else "peft not installed",
            install_command='pip install -e ".[recovery]"',
        ),
        "quantization": OptionalExtraStatus(
            installed=has_bnb,
            details="bitsandbytes available" if has_bnb else "bitsandbytes not installed",
            install_command='pip install -e ".[quantization]"',
        ),
        "llama.cpp": OptionalExtraStatus(
            installed=has_gguf,
            details="convert_hf_to_gguf.py found" if has_gguf else "convert_hf_to_gguf.py not on PATH",
            install_command="export PRUNEQUEST_GGUF_CONVERTER=/path/to/llama.cpp/convert_hf_to_gguf.py",
        ),
    }


def _detect_hf_auth(*, query_network: bool = False) -> HfAuthStatus:
    """Reports boolean HF auth state + optional username without ever exposing tokens."""
    env_source = (
        "HF_TOKEN"
        if os.environ.get("HF_TOKEN")
        else ("HUGGINGFACE_HUB_TOKEN" if os.environ.get("HUGGINGFACE_HUB_TOKEN") else None)
    )
    hf_home = Path(os.environ.get("HF_HOME") or (Path.home() / ".cache" / "huggingface")).expanduser()
    token_file = hf_home / "token"
    has_file = token_file.is_file() and token_file.stat().st_size > 0
    logged_in = bool(env_source or has_file)
    source = env_source or ("cache_token" if has_file else None)

    username: Optional[str] = None
    if logged_in and query_network:
        try:
            from huggingface_hub import HfApi

            info = HfApi().whoami()
            if isinstance(info, dict):
                username = str(info.get("name") or info.get("fullname") or "") or None
        except Exception:
            username = None

    return HfAuthStatus(logged_in=logged_in, username=username, source=source)


def _fetch_latest_pypi_version() -> Optional[str]:
    req = urllib.request.Request(
        "https://pypi.org/pypi/prunequest/json",
        headers={"User-Agent": "PruneQuest-Studio"},
    )
    try:
        with urllib.request.urlopen(req, timeout=4.0) as resp:  # noqa: S310 - fixed HTTPS PyPI URL
            payload = json.loads(resp.read().decode("utf-8"))
            version = payload.get("info", {}).get("version")
            return str(version) if version else None
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        return None


@router.get("/health")
def get_health():
    """Health check endpoint."""
    return {"status": "ok", "version": __version__}


@router.get("/system", response_model=SystemInfoResponse)
def get_system_info():
    """Returns detected hardware, PyTorch, CUDA/ROCm, optional extras, and workspace info."""
    report = HardwareInspector.inspect()
    devices = HardwareInspector.list_available_devices(
        system_ram_gb=report.system_ram_gb,
        available_ram_gb=report.available_ram_gb,
    )
    runs_root = str(Path(JobManager().runs_root).expanduser().resolve())
    return SystemInfoResponse(
        os_name=platform.system(),
        python_version=platform.python_version(),
        torch_version=torch.__version__,
        cuda_available=report.cuda_available,
        device_name=report.device_name,
        vram_total_gb=report.total_vram_gb,
        vram_free_gb=report.free_vram_gb,
        ram_total_gb=report.system_ram_gb,
        ram_free_gb=report.available_ram_gb,
        cpu_cores=os.cpu_count() or 1,
        backend=report.backend,
        mps_available=report.mps_available,
        free_disk_gb=report.free_disk_gb,
        available_devices=devices,
        prunequest_version=__version__,
        cuda_version=torch.version.cuda,
        rocm_version=getattr(torch.version, "hip", None),
        driver_version=_detect_gpu_driver_version() if report.cuda_available else None,
        runs_root=runs_root,
        cloudflared_available=bool(find_cloudflared()),
        proxy_hosts_configured=bool(parse_proxy_hosts()),
        optional_extras=_detect_optional_extras(),
        hf_auth=_detect_hf_auth(query_network=False),
    )


@router.get("/system/diagnostics")
def get_system_diagnostics(
    check_updates: bool = Query(default=False),
    check_hf: bool = Query(default=False),
) -> Dict[str, Any]:
    """Returns extended diagnostics including opt-in PyPI update and HF whoami checks."""
    base = get_system_info().model_dump()
    if check_hf:
        base["hf_auth"] = _detect_hf_auth(query_network=True).model_dump()
    latest_version = _fetch_latest_pypi_version() if check_updates else None
    update_available = bool(latest_version and latest_version != __version__)
    return {
        **base,
        "latest_version": latest_version,
        "update_available": update_available,
        "checked_updates": check_updates,
        "checked_hf": check_hf,
    }
