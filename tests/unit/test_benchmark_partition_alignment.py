"""Partition alignment and evaluation-device behaviour of the benchmark adapters.

Covers the review findings on the configured-benchmark fix:
  * partitions must follow the calibration partition sizes instead of the adapter defaults
    (otherwise calibration/screening rows leak into the acceptance slice);
  * small datasets must shrink the dev slice instead of aborting the run;
  * evaluation on a CPU device must not touch CUDA state, and the configured batch size
    must actually be used for generation.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from prunequest.benchmarks.gsm8k import GSM8KBenchmark
from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.benchmarks.spec import (
    BenchmarkSpec,
    DatasetConfig,
    DatasetFields,
    NativeBenchmark,
    ScoringConfig,
)
from prunequest.exceptions import BenchmarkError

FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "benchmarks" / "non_math_exact_match.json"


class _Tensors(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    pad_token = None
    eos_token = "<eos>"
    padding_side = "right"

    def __call__(self, text, return_tensors=None, padding=False):
        prompts = [text] if isinstance(text, str) else list(text)
        encoded = [[11, 12, 13] for _ in prompts]
        width = max(len(e) for e in encoded) if padding else len(encoded[0])
        ids = []
        for row in encoded:
            pad = width - len(row)
            ids.append([0] * pad + row if self.padding_side == "left" else row + [0] * pad)
        return _Tensors(
            {
                "input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.ones((len(prompts), width), dtype=torch.long),
            }
        )

    def decode(self, token_ids, skip_special_tokens=True):
        if hasattr(token_ids, "tolist"):
            token_ids = token_ids.tolist()
        return " ".join(str(t) for t in token_ids)


class _FakeModel:
    """Minimal stand-in that appends one token per row and records call shapes."""

    def __init__(self, generated_token=5, answer="5"):
        self.generated_token = generated_token
        self.answer = answer
        self.call_shapes = []

    def eval(self):
        return self

    def generate(self, input_ids, attention_mask=None, max_new_tokens=8, **kwargs):
        rows = input_ids.shape[0]
        self.call_shapes.append(tuple(input_ids.shape))
        return torch.cat([input_ids, torch.full((rows, 1), self.generated_token)], dim=1)


def _fake_gsm8k_dataset(train_rows=900, test_rows=10, answer="#### 5"):
    train = [{"question": f"question {i}", "answer": answer} for i in range(train_rows)]
    test = [{"question": f"test {i}", "answer": answer} for i in range(test_rows)]
    return {"train": train, "test": test}


def test_configured_partitions_replace_adapter_defaults():
    benchmark = GSM8KBenchmark(seed=42)
    with patch("prunequest.benchmarks.gsm8k.load_dataset", return_value=_fake_gsm8k_dataset()):
        benchmark.configure_partitions(
            calibration_samples=8, screening_samples=4, acceptance_samples=6
        )
        splits = benchmark.load_data()

    assert len(splits["calibration"]) == 8
    assert len(splits["screening"]) == 4
    assert len(splits["dev"]) == 6
    assert splits["acceptance"] is splits["dev"]


def test_configured_partitions_keep_evaluation_disjoint_from_calibration():
    benchmark = GSM8KBenchmark(seed=42)
    with patch("prunequest.benchmarks.gsm8k.load_dataset", return_value=_fake_gsm8k_dataset()):
        benchmark.configure_partitions(
            calibration_samples=128, screening_samples=64, acceptance_samples=512
        )
        splits = benchmark.load_data()

    calibration_and_screening = {s.id for s in splits["calibration"] + splits["screening"]}
    dev_ids = {s.id for s in splits["dev"]}

    assert len(calibration_and_screening) == 192
    assert len(dev_ids) == 512
    assert calibration_and_screening.isdisjoint(dev_ids)


def test_small_dataset_clamps_dev_instead_of_failing():
    benchmark = GSM8KBenchmark(seed=42)
    with patch(
        "prunequest.benchmarks.gsm8k.load_dataset",
        return_value=_fake_gsm8k_dataset(train_rows=120),
    ):
        benchmark.configure_partitions(
            calibration_samples=32, screening_samples=16, acceptance_samples=512
        )
        splits = benchmark.load_data()

    assert len(splits["calibration"]) == 32
    assert len(splits["screening"]) == 16
    assert len(splits["dev"]) == 120 - 32 - 16


def test_dataset_without_rows_for_dev_still_raises():
    benchmark = GSM8KBenchmark(seed=42)
    with patch(
        "prunequest.benchmarks.gsm8k.load_dataset",
        return_value=_fake_gsm8k_dataset(train_rows=40),
    ):
        benchmark.configure_partitions(
            calibration_samples=32, screening_samples=16, acceptance_samples=64
        )
        with pytest.raises(BenchmarkError):
            benchmark.load_data()


def test_native_benchmark_clamps_dev_partition():
    benchmark = NativeBenchmark(
        BenchmarkSpec(
            name="color-names",
            dataset=DatasetConfig(
                source="json",
                path=str(FIXTURE_PATH),
                fields=DatasetFields(input="question", target="answer"),
            ),
            scoring=ScoringConfig(metric="exact_match"),
        )
    )
    benchmark.configure_partitions(
        calibration_samples=0, screening_samples=0, acceptance_samples=9999
    )
    splits = benchmark.load_data()

    # The fixture only holds one row, so the dev request must be clamped instead of failing.
    assert len(splits["calibration"]) == 0
    assert len(splits["dev"]) == 1


def test_evaluate_on_cpu_does_not_touch_cuda_state():
    benchmark = GSM8KBenchmark(seed=42)
    tokenizer = _FakeTokenizer()
    model = _FakeModel()

    with patch("prunequest.benchmarks.gsm8k.load_dataset", return_value=_fake_gsm8k_dataset()), patch(
        "torch.cuda.is_available", return_value=True
    ), patch(
        "torch.cuda.reset_peak_memory_stats", side_effect=AssertionError("CUDA state touched on CPU")
    ), patch(
        "torch.cuda.max_memory_allocated", side_effect=AssertionError("CUDA state touched on CPU")
    ):
        benchmark.configure_partitions(
            calibration_samples=2, screening_samples=1, acceptance_samples=3
        )
        result = benchmark.evaluate(
            model=model, tokenizer=tokenizer, split_name="dev", max_samples=2, device="cpu"
        )

    assert result.total == 2
    assert result.correct == 2
    assert result.peak_vram_gb == 0.0


def test_configured_batch_size_batches_generation():
    benchmark = GSM8KBenchmark(seed=42, batch_size=2)
    tokenizer = _FakeTokenizer()
    model = _FakeModel()

    with patch("prunequest.benchmarks.gsm8k.load_dataset", return_value=_fake_gsm8k_dataset()):
        benchmark.configure_partitions(
            calibration_samples=2, screening_samples=1, acceptance_samples=4
        )
        result = benchmark.evaluate(
            model=model, tokenizer=tokenizer, split_name="dev", max_samples=4, device="cpu"
        )

    assert result.total == 4
    assert result.correct == 4
    assert model.call_shapes == [(2, 3), (2, 3)], "batch_size=2 must issue two batched generations"


def test_registry_passes_batch_size_to_native_benchmarks():
    benchmark = BenchmarkRegistry.get_benchmark("gsm8k", batch_size=4)
    assert isinstance(benchmark, GSM8KBenchmark)
    assert benchmark.batch_size == 4


@pytest.mark.parametrize("strategy", ["flap", "joint"])
def test_optimizers_align_benchmark_partitions_with_calibration_config(tmp_path, strategy):
    from prunequest.flap.config import CalibrationConfig, EvaluationConfig, FLAPConfig, ModelConfig
    from prunequest.flap.core.optimizer import FLAPOptimizer
    from prunequest.sweep.config import JointSweepConfig
    from prunequest.sweep.optimizer import JointIncrementalOptimizer

    benchmark = MagicMock()
    benchmark.name = "color-names"
    benchmark.metric_name = "exact_match"
    benchmark.metric_direction = "higher"

    calibration = CalibrationConfig(num_samples=8, screening_samples=4, acceptance_samples=16)
    evaluation = EvaluationConfig(benchmark="color-names", batch_size=2, max_new_tokens=24)
    if strategy == "flap":
        config = FLAPConfig(
            model=ModelConfig(device="cpu"),
            calibration=calibration,
            evaluation=evaluation,
            output_dir=str(tmp_path / "flap-partitions"),
        )
        optimizer_type = FLAPOptimizer
    else:
        config = JointSweepConfig(
            model=ModelConfig(device="cpu"),
            calibration=calibration,
            evaluation=evaluation,
            output_dir=str(tmp_path / "joint-partitions"),
        )
        optimizer_type = JointIncrementalOptimizer

    with patch.object(BenchmarkRegistry, "get_benchmark", return_value=benchmark):
        optimizer = optimizer_type(config)

    optimizer.model = object()
    optimizer.tokenizer = object()
    benchmark.evaluate.return_value = object()
    optimizer._evaluate_benchmark()

    benchmark.configure_partitions.assert_called_once_with(
        calibration_samples=8, screening_samples=4, acceptance_samples=16
    )
