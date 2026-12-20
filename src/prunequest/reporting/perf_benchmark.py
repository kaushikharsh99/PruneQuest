"""
Inference performance benchmarking before and after pruning (#78).
Measures prefill latency, decode tokens/sec, and peak memory with warm-up and repeats.
"""

from dataclasses import asdict, dataclass
import json
import os
import statistics
import time
from typing import Any, Dict, List

import torch


@dataclass
class PerfBenchmarkConfig:
    warmup_runs: int = 1
    repeat_runs: int = 3
    prompt_length: int = 32
    max_new_tokens: int = 32
    device: str = "cpu"
    dtype: str = "bfloat16"


@dataclass
class PerfMetrics:
    prefill_latency_ms: float
    decode_tokens_per_sec: float
    peak_memory_gb: float
    prompt_length: int
    max_new_tokens: int
    warmup_runs: int
    repeat_runs: int
    device: str
    dtype: str


class InferencePerfBenchmarker:
    """Deterministic inference performance benchmarker for baseline vs pruned models."""

    @classmethod
    def measure_model(
        cls,
        model: Any,
        tokenizer: Any,
        config: PerfBenchmarkConfig,
    ) -> PerfMetrics:
        model.eval()
        vocab_size = getattr(getattr(model, "config", None), "vocab_size", 100) or 100
        pad_id = getattr(tokenizer, "pad_token_id", None) or getattr(tokenizer, "eos_token_id", None) or 0
        input_ids = torch.randint(0, min(vocab_size, 1000), (1, config.prompt_length), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        use_cuda = "cuda" in str(config.device) and torch.cuda.is_available()
        
        if use_cuda:
            input_ids = input_ids.to(config.device)
            attention_mask = attention_mask.to(config.device)

        for _ in range(max(0, config.warmup_runs)):
            with torch.inference_mode():
                _ = model(input_ids=input_ids, attention_mask=attention_mask)
                _ = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=config.max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
        if use_cuda:
            torch.cuda.synchronize(config.device)
            torch.cuda.reset_peak_memory_stats(config.device)
            
        prefill_ms_list: List[float] = []
        decode_tps_list: List[float] = []
        for _ in range(max(1, config.repeat_runs)):
            if use_cuda:
                torch.cuda.synchronize(config.device)
                
            t0 = time.perf_counter()
            with torch.inference_mode():
                _ = model(input_ids=input_ids, attention_mask=attention_mask)
            if use_cuda:
                torch.cuda.synchronize(config.device)
                
            prefill_ms_list.append((time.perf_counter() - t0) * 1000.0)
            if use_cuda:
                torch.cuda.synchronize(config.device)
                
            t1 = time.perf_counter()
            with torch.inference_mode():
                out = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    max_new_tokens=config.max_new_tokens,
                    do_sample=False,
                    pad_token_id=pad_id,
                )
            if use_cuda:
                torch.cuda.synchronize(config.device)
                
            gen_elapsed = max(time.perf_counter() - t1, 1e-6)
            generated_tokens = max(1, int(out.shape[1] - input_ids.shape[1]))
            decode_tps_list.append(generated_tokens / gen_elapsed)

        peak_gb = 0.0
        if use_cuda:
            peak_gb = torch.cuda.max_memory_allocated(config.device) / (1024 ** 3)

        return PerfMetrics(
            prefill_latency_ms=round(statistics.mean(prefill_ms_list), 3),
            decode_tokens_per_sec=round(statistics.mean(decode_tps_list), 2),
            peak_memory_gb=round(peak_gb, 4),
            prompt_length=config.prompt_length,
            max_new_tokens=config.max_new_tokens,
            warmup_runs=config.warmup_runs,
            repeat_runs=config.repeat_runs,
            device=str(config.device),
            dtype=config.dtype,
        )

    @classmethod
    def write_comparison(
        cls,
        baseline: PerfMetrics,
        pruned: PerfMetrics,
        output_path: str,
    ) -> Dict[str, Any]:
        speedup = (
            round(pruned.decode_tokens_per_sec / baseline.decode_tokens_per_sec, 4)
            if baseline.decode_tokens_per_sec > 0
            else 1.0
        )
        prefill_ratio = (
            round(baseline.prefill_latency_ms / pruned.prefill_latency_ms, 4)
            if pruned.prefill_latency_ms > 0
            else 1.0
        )
        payload = {
            "baseline": asdict(baseline),
            "pruned": asdict(pruned),
            "decode_speedup_x": speedup,
            "prefill_speedup_x": prefill_ratio,
            "peak_memory_delta_gb": round(pruned.peak_memory_gb - baseline.peak_memory_gb, 4),
        }
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        return payload
