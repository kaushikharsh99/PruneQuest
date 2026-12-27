"""
Hardware inspection, memory estimation, and auto-device selection for PruneQuest.
"""

from dataclasses import dataclass, field
import os
from pathlib import Path
import shutil
from typing import Any, Dict, List, Optional
import torch


@dataclass
class HardwareReport:
    cuda_available: bool
    device_name: str
    total_vram_gb: float
    free_vram_gb: float
    system_ram_gb: float
    available_ram_gb: float
    free_disk_gb: float
    recommended_device: str
    is_cpu_only: bool
    backend: str = "cpu"
    mps_available: bool = False
    available_devices: List[Dict[str, Any]] = field(default_factory=list)


class HardwareInspector:
    """
    Inspects physical hardware headroom, available VRAM/RAM, and disk space
    to automatically determine device placement and preflight feasibility.
    """

    @classmethod
    def inspect(cls, target_dir: str = ".", device: Optional[str] = None) -> HardwareReport:
        cuda_avail = torch.cuda.is_available()
        dev_name = "CPU"
        total_vram = 0.0
        free_vram = 0.0
        requested = device.strip().lower() if device else "auto"
        selected_index = 0 if cuda_avail and requested in ("auto", "none") else None

        if requested not in ("auto", "none", "cpu", "mps"):
            selected_index = cls._parse_cuda_index(requested)
            if not cuda_avail:
                raise ValueError(
                    f"CUDA device '{device}' was requested, but CUDA is not available on this system. "
                    "Please select --device cpu or ensure NVIDIA drivers and PyTorch CUDA are installed."
                )
            device_count = torch.cuda.device_count()
            if selected_index >= device_count:
                raise ValueError(
                    f"CUDA device '{device}' was requested, but only {device_count} CUDA device(s) are available."
                )

        if cuda_avail and selected_index is not None:
            try:
                dev_name = torch.cuda.get_device_name(selected_index)
                free_b, total_b = torch.cuda.mem_get_info(selected_index)
                total_vram = round(total_b / (1024**3), 2)
                free_vram = round(free_b / (1024**3), 2)
            except Exception:
                pass

        # System RAM inspection
        total_ram = 0.0
        avail_ram = 0.0
        try:
            import psutil
            mem = psutil.virtual_memory()
            total_ram = round(mem.total / (1024**3), 2)
            avail_ram = round(mem.available / (1024**3), 2)
        except Exception:
            # Fallback to sysconf if psutil not present
            try:
                pages = os.sysconf("SC_PHYS_PAGES")
                page_size = os.sysconf("SC_PAGE_SIZE")
                total_ram = round((pages * page_size) / (1024**3), 2)
                avail_ram = total_ram * 0.5  # estimate
            except Exception:
                pass

        # Disk space
        check_path = Path(target_dir).resolve()
        while not check_path.exists():
            check_path = check_path.parent
        free_disk = shutil.disk_usage(check_path).free
        free_disk_gb = round(free_disk / (1024**3), 2)

        # Detect accelerator backends without probing unselected CUDA devices
        hip_ver = getattr(getattr(torch, "version", None), "hip", None)
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_avail = bool(mps_backend is not None and mps_backend.is_available())
        xpu_mod = getattr(torch, "xpu", None)
        xpu_avail = bool(
            xpu_mod is not None and callable(getattr(xpu_mod, "is_available", None)) and xpu_mod.is_available()
        )

        available_devices: List[Dict[str, Any]] = []
        if cuda_avail and selected_index is not None:
            backend = "rocm" if hip_ver else "cuda"
            available_devices.append({
                "id": f"cuda:{selected_index}",
                "label": dev_name,
                "backend": backend,
                "vram_total_gb": total_vram,
                "vram_free_gb": free_vram,
            })
        elif requested == "cpu":
            backend = "cpu"
        elif cuda_avail:
            backend = "rocm" if hip_ver else "cuda"
        elif mps_avail:
            backend = "mps"
            dev_name = "Apple Silicon (MPS)"
            available_devices.append({
                "id": "mps",
                "label": dev_name,
                "backend": "mps",
                "vram_total_gb": total_ram,
                "vram_free_gb": avail_ram,
            })
        elif xpu_avail:
            backend = "xpu"
            dev_name = "Intel XPU"
            available_devices.append({
                "id": "xpu",
                "label": dev_name,
                "backend": "xpu",
                "vram_total_gb": 0.0,
                "vram_free_gb": 0.0,
            })
        else:
            backend = "cpu"

        available_devices.append({
            "id": "cpu",
            "label": "CPU",
            "backend": "cpu",
            "vram_total_gb": total_ram,
            "vram_free_gb": avail_ram,
        })

        # Device recommendation: CUDA/ROCm if >= 2.0GB VRAM available, else CPU
        rec_device = f"cuda:{selected_index}" if (selected_index is not None and free_vram >= 2.0) else "cpu"

        return HardwareReport(
            cuda_available=cuda_avail,
            device_name=dev_name,
            total_vram_gb=total_vram,
            free_vram_gb=free_vram,
            system_ram_gb=total_ram,
            available_ram_gb=avail_ram,
            free_disk_gb=free_disk_gb,
            recommended_device=rec_device,
            is_cpu_only=not (cuda_avail or mps_avail or xpu_avail),
            backend=backend,
            mps_available=mps_avail,
            available_devices=available_devices,
        )

    @classmethod
    def list_available_devices(cls, system_ram_gb: float = 0.0, available_ram_gb: float = 0.0) -> List[Dict[str, Any]]:
        """Enumerates all visible accelerator devices for Studio hardware reporting."""
        devices: List[Dict[str, Any]] = []
        cuda_avail = torch.cuda.is_available()
        hip_ver = getattr(getattr(torch, "version", None), "hip", None)
        mps_backend = getattr(getattr(torch, "backends", None), "mps", None)
        mps_avail = bool(mps_backend is not None and mps_backend.is_available())
        xpu_mod = getattr(torch, "xpu", None)
        xpu_avail = bool(
            xpu_mod is not None and callable(getattr(xpu_mod, "is_available", None)) and xpu_mod.is_available()
        )
        if cuda_avail:
            gpu_backend = "rocm" if hip_ver else "cuda"
            try:
                count = torch.cuda.device_count()
            except Exception:
                count = 0
            for idx in range(count):
                g_name, g_free, g_total = f"GPU {idx}", 0.0, 0.0
                try:
                    g_name = torch.cuda.get_device_name(idx)
                    f_b, t_b = torch.cuda.mem_get_info(idx)
                    g_free = round(f_b / (1024**3), 2)
                    g_total = round(t_b / (1024**3), 2)
                except Exception:
                    pass
                devices.append({
                    "id": f"cuda:{idx}",
                    "label": g_name,
                    "backend": gpu_backend,
                    "vram_total_gb": g_total,
                    "vram_free_gb": g_free,
                })
        elif mps_avail:
            devices.append({
                "id": "mps",
                "label": "Apple Silicon (MPS)",
                "backend": "mps",
                "vram_total_gb": system_ram_gb,
                "vram_free_gb": available_ram_gb,
            })
        elif xpu_avail:
            devices.append({
                "id": "xpu",
                "label": "Intel XPU",
                "backend": "xpu",
                "vram_total_gb": 0.0,
                "vram_free_gb": 0.0,
            })
        devices.append({
            "id": "cpu",
            "label": "CPU",
            "backend": "cpu",
            "vram_total_gb": system_ram_gb,
            "vram_free_gb": available_ram_gb,
        })
        return devices

    @classmethod
    def resolve_device(cls, requested_device: Optional[str] = None) -> str:
        """
        Resolves the execution device.
        If 'auto' or None, automatically selects based on hardware inspection.
        If explicit (e.g. 'cuda:0', 'cpu'), validates and honors the override.
        """
        if not requested_device:
            report = cls.inspect()
            return report.recommended_device

        dev = requested_device.strip().lower()
        if dev in ("", "auto", "none"):
            report = cls.inspect()
            return report.recommended_device
        if dev.startswith("cuda"):
            index = cls._parse_cuda_index(dev)
            if not torch.cuda.is_available():
                raise ValueError(
                    f"CUDA device '{requested_device}' was requested, but CUDA is not available on this system. "
                    "Please select --device cpu or ensure NVIDIA drivers and PyTorch CUDA are installed."
                )
            device_count = torch.cuda.device_count()
            if index >= device_count:
                raise ValueError(
                    f"CUDA device '{requested_device}' was requested, but only {device_count} CUDA device(s) are available."
                )
        # Return the normalized identifier so callers can rely on a canonical form
        # ("  CUDA:1  " -> "cuda:1") for startswith checks and downstream lookups.
        return dev

    @staticmethod
    def _parse_cuda_index(device: str) -> int:
        if device == "cuda":
            return 0
        prefix, separator, index = device.partition(":")
        if prefix != "cuda" or not separator or not index.isdecimal():
            raise ValueError(f"Invalid CUDA device '{device}'. Expected 'cuda' or 'cuda:N'.")
        return int(index)

    @classmethod
    def estimate_memory_needs(cls, num_params: int) -> dict:
        """
        Estimates model weights and working memory requirements in gigabytes.
        """
        # bfloat16: 2 bytes per param
        weights_gb = round((num_params * 2) / (1024**3), 2)
        # Working memory buffer for activations & gradients during calibration/screening (~40% overhead)
        working_gb = round(weights_gb * 1.4, 2)
        # Checkpoint serialization space on disk
        disk_needed_gb = round(weights_gb * 1.2, 2)

        return {
            "weights_gb": weights_gb,
            "working_memory_gb": working_gb,
            "disk_needed_gb": disk_needed_gb,
        }
