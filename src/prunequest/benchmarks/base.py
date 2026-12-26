"""
Base benchmark interface and data structures.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Any, List, Optional, Tuple
from transformers import PreTrainedModel, PreTrainedTokenizer


@dataclass
class BenchmarkSample:
    id: str
    question: str
    gold_answer: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationResult:
    total: int
    correct: int
    accuracy: float
    records: List[Dict[str, Any]] = field(default_factory=list)
    total_tokens: int = 0
    total_time_sec: float = 0.0
    tokens_per_sec: float = 0.0
    peak_vram_gb: float = 0.0
    # Optional additional scores, separate from the legacy primary score.
    metrics: Dict[str, float] = field(default_factory=dict)


class BaseBenchmark(ABC):
    """
    Abstract interface for benchmark adapters.
    Declares metric semantics, split policies, prompting, and evaluation routines.
    """

    metric_name: str = "accuracy"
    metric_direction: str = "higher"  # 'higher' or 'lower'
    requires_generation: bool = True

    def __init__(
        self,
        name: str = "benchmark",
        seed: int = 42,
        max_new_tokens: int = 512,
        batch_size: int = 1,
    ):
        self.name = name
        self.seed = seed
        self.max_new_tokens = max_new_tokens
        self.batch_size = max(1, int(batch_size))
        self.data_splits: Dict[str, List[BenchmarkSample]] = {}
        # Partition sizes shared with the calibration pipeline (DatasetManager).
        # Empty until configure_partitions() is called; load_data() then falls back
        # to the adapter defaults.
        self.partition_sizes: Dict[str, int] = {}

    def configure_partitions(
        self,
        calibration_samples: Optional[int] = None,
        screening_samples: Optional[int] = None,
        acceptance_samples: Optional[int] = None,
    ) -> None:
        """Align deterministic partitions with the calibration pipeline.

        Adapters shuffle with ``random.Random(seed)`` exactly like
        ``DatasetManager.load_and_partition``. Reusing the same sizes *and* seed is
        what makes the evaluation slice identical to the acceptance slice, so no
        calibration/screening row can leak into evaluation (and the other way round).
        """
        sizes: Dict[str, int] = {}
        if calibration_samples is not None:
            sizes["calibration"] = int(calibration_samples)
        if screening_samples is not None:
            sizes["screening"] = int(screening_samples)
        if acceptance_samples is not None:
            sizes["dev"] = int(acceptance_samples)
        if sizes == self.partition_sizes:
            return
        self.partition_sizes.update(sizes)
        self.data_splits = {}
        if getattr(self, "_loaded_samples", None) is not None:
            self._loaded_samples = None

    def _resolve_partition_sizes(
        self,
        calibration_size: Optional[int],
        screening_size: Optional[int],
        dev_size: Optional[int],
        defaults: Tuple[int, int, int],
    ) -> Tuple[int, int, int]:
        """Return (calibration, screening, dev) sizes, preferring configured values."""
        default_calib, default_screen, default_dev = defaults
        calib = self.partition_sizes.get(
            "calibration", default_calib if calibration_size is None else calibration_size
        )
        screen = self.partition_sizes.get(
            "screening", default_screen if screening_size is None else screening_size
        )
        dev = self.partition_sizes.get("dev", default_dev if dev_size is None else dev_size)
        return max(0, int(calib)), max(0, int(screen)), max(0, int(dev))

    @abstractmethod
    def load_data(self) -> Dict[str, List[BenchmarkSample]]:
        """Download or load dataset and construct deterministic partitions."""
        pass

    def format_prompt(self, tokenizer: PreTrainedTokenizer, sample: BenchmarkSample) -> str:
        """Construct model-compatible inference prompt."""
        return sample.question

    def verify_answer(self, prediction_text: str, gold_str: str) -> Tuple[bool, str, str]:
        """
        Verify prediction against gold answer.
        Returns: (is_correct, parsed_pred, cleaned_gold).
        """
        is_correct = prediction_text.strip() == gold_str.strip()
        return is_correct, prediction_text.strip(), gold_str.strip()

    @abstractmethod
    def evaluate(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizer,
        split_name: str = "smoke",
        max_samples: Optional[int] = None,
        device: str = "cuda:0",
        progress_callback: Optional[Any] = None,
    ) -> EvaluationResult:
        """Run inference evaluation over the selected benchmark split."""
        pass


def tokenize_left_padded_batch(tokenizer: PreTrainedTokenizer, prompts: List[str], device: str):
    """Tokenize a prompt batch with left padding so generation starts at a uniform offset."""
    pad_token = getattr(tokenizer, "pad_token", None) or getattr(tokenizer, "eos_token", None)
    original_pad = getattr(tokenizer, "pad_token", None)
    original_side = getattr(tokenizer, "padding_side", "right")
    try:
        if pad_token is not None and original_pad is None:
            tokenizer.pad_token = pad_token
        tokenizer.padding_side = "left"
        return tokenizer(prompts, return_tensors="pt", padding=True).to(device)
    finally:
        tokenizer.padding_side = original_side
        if original_pad is None and pad_token is not None:
            tokenizer.pad_token = None


def batched_generate_texts(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizer,
    prompts: List[str],
    device: str,
    batch_size: int = 1,
    max_new_tokens: int = 512,
    do_sample: bool = False,
    temperature: Optional[float] = None,
    oom_backoff: bool = True,
) -> List[Tuple[str, int, float]]:
    """
    Generate completions for prompts in left-padded batches with optional OOM auto-backoff.
    Returns list of (generated_text, num_generated_tokens, batch_elapsed_per_sample).
    """
    import time
    import torch
    from prunequest.reporting.metrics import clean_gpu_memory

    results: List[Tuple[str, int, float]] = []
    curr_bs = max(1, int(batch_size or 1))
    idx = 0
    total = len(prompts)
    pad_id = (
        getattr(tokenizer, "pad_token_id", None)
        if getattr(tokenizer, "pad_token_id", None) is not None
        else getattr(tokenizer, "eos_token_id", None)
    )

    while idx < total:
        chunk = prompts[idx:idx + curr_bs]
        try:
            t0 = time.perf_counter()
            if len(chunk) == 1:
                gen_inputs = tokenizer(chunk[0], return_tensors="pt").to(device)
            else:
                gen_inputs = tokenize_left_padded_batch(tokenizer, chunk, device)
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "do_sample": do_sample,
                "pad_token_id": pad_id,
            }
            if do_sample and temperature is not None:
                gen_kwargs["temperature"] = temperature
            with torch.inference_mode():
                outputs = model.generate(**gen_inputs, **gen_kwargs)
            elapsed = time.perf_counter() - t0
            prompt_width = gen_inputs["input_ids"].shape[1]
            per_sample_time = elapsed / max(1, len(chunk))
            for row_idx in range(len(chunk)):
                gen_ids = outputs[row_idx][prompt_width:]
                text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                results.append((text, len(gen_ids), per_sample_time))
            idx += len(chunk)
        except RuntimeError as exc:
            if oom_backoff and curr_bs > 1 and "out of memory" in str(exc).lower():
                clean_gpu_memory(device)
                curr_bs = max(1, curr_bs // 2)
                continue
            raise

    return results
