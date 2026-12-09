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
