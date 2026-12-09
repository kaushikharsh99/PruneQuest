"""
Hardware inspection, memory estimation, and auto-device selection for PruneQuest.
"""

from dataclasses import dataclass
import os
from pathlib import Path
import shutil
from typing import Optional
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

        # Device recommendation: CUDA if >= 2.0GB VRAM available, else CPU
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
            is_cpu_only=not cuda_avail,
        )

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
