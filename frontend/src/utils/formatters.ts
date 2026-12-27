import { SystemInfo } from '../types';

export function formatDeviceLabel(systemInfo?: SystemInfo): string {
  if (!systemInfo) return 'Detecting...';
  if (systemInfo.cuda_available) return systemInfo.device_name;
  if (systemInfo.mps_available || systemInfo.backend === 'mps') {
    return systemInfo.device_name || 'Apple Silicon (MPS)';
  }
  if (systemInfo.backend === 'xpu') {
    return systemInfo.device_name || 'Intel XPU';
  }
  if (systemInfo.backend === 'rocm') {
    return systemInfo.device_name || 'AMD ROCm';
  }
  return 'CPU Only';
}

export function formatDeviceMemory(systemInfo?: SystemInfo): string {
  if (!systemInfo) return '';
  if (systemInfo.cuda_available && systemInfo.vram_total_gb > 0) {
    return `${systemInfo.vram_free_gb.toFixed(1)} / ${systemInfo.vram_total_gb.toFixed(1)} GB VRAM`;
  }
  return `${systemInfo.ram_free_gb.toFixed(1)} / ${systemInfo.ram_total_gb.toFixed(1)} GB RAM`;
}

export function isZeroBaselineRun(run: {
  zero_baseline?: boolean;
  baseline_accuracy?: number | null;
  original_parameters?: number;
}): boolean {
  if (run.zero_baseline) return true;
  if (
    typeof run.baseline_accuracy === 'number' &&
    run.baseline_accuracy <= 0 &&
    typeof run.original_parameters === 'number' &&
    run.original_parameters > 0
  ) {
    return true;
  }
  return false;
}
