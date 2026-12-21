import sqlite3
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.benchmarks.spec import BenchmarkSpec, DatasetConfig, DatasetFields, NativeBenchmark, ScoringConfig
from prunequest.exceptions import BenchmarkError
from prunequest.flap.config import CalibrationConfig, EvaluationConfig, FLAPConfig, ModelConfig
from prunequest.flap.core.optimizer import FLAPOptimizer
from prunequest.flap.core.tracker import ExperimentTracker
from prunequest.sweep.config import JointSweepConfig
from prunequest.sweep.optimizer import JointIncrementalOptimizer
from prunequest.sweep.tracker import JointExperimentTracker
from prunequest.benchmarks.scoring import verify_gsm8k_answer


FIXTURE_PATH = Path(__file__).parents[1] / "fixtures" / "benchmarks" / "non_math_exact_match.json"


def test_non_math_exact_match_fixture_uses_declared_scorer():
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

    dev_sample = benchmark.load_data(calibration_size=0, screening_size=0, dev_size=1)["dev"][0]

    assert benchmark._score("blue", dev_sample.gold_answer)
    assert not verify_gsm8k_answer("blue", dev_sample.gold_answer)[0]
    assert benchmark.metric_name == "exact_match"
    assert benchmark.metric_direction == "higher"


@pytest.mark.parametrize("strategy", ["flap", "joint"])
def test_optimizer_uses_configured_benchmark_for_dev_acceptance(tmp_path, strategy):
    benchmark = MagicMock()
    benchmark.name = "color-names"
    benchmark.metric_name = "exact_match"
    benchmark.metric_direction = "higher"
    expected_result = object()

    if strategy == "flap":
        config = FLAPConfig(
            model=ModelConfig(device="cpu"),
            calibration=CalibrationConfig(acceptance_samples=3),
            evaluation=EvaluationConfig(benchmark="color-names", batch_size=2, max_new_tokens=24),
            output_dir=str(tmp_path / "flap"),
        )
        optimizer_type = FLAPOptimizer
    else:
        config = JointSweepConfig(
            model=ModelConfig(device="cpu"),
            calibration=CalibrationConfig(acceptance_samples=3),
            evaluation=EvaluationConfig(benchmark="color-names", batch_size=2, max_new_tokens=24),
            output_dir=str(tmp_path / "joint"),
        )
        optimizer_type = JointIncrementalOptimizer

    with patch.object(BenchmarkRegistry, "get_benchmark", return_value=benchmark) as get_benchmark:
        optimizer = optimizer_type(config)

    get_benchmark.assert_called_once_with(
        "color-names",
        primary_metric=None,
        seed=config.calibration.seed,
        max_new_tokens=24,
        batch_size=2,
    )

    optimizer.model = object()
    optimizer.tokenizer = object()
    benchmark.evaluate.return_value = expected_result

    assert optimizer._evaluate_benchmark() is expected_result
    benchmark.evaluate.assert_called_once_with(
        model=optimizer.model,
        tokenizer=optimizer.tokenizer,
        split_name="dev",
        max_samples=3,
        device="cpu",
    )


@pytest.mark.parametrize("strategy", ["flap", "joint"])
def test_optimizers_reject_lower_is_better_benchmarks(tmp_path, strategy):
    benchmark = MagicMock()
    benchmark.name = "perplexity-task"
    benchmark.metric_name = "perplexity"
    benchmark.metric_direction = "lower"
    if strategy == "flap":
        config = FLAPConfig(output_dir=str(tmp_path / "unsupported-flap"))
        optimizer_type = FLAPOptimizer
    else:
        config = JointSweepConfig(output_dir=str(tmp_path / "unsupported-joint"))
        optimizer_type = JointIncrementalOptimizer

    with patch.object(BenchmarkRegistry, "get_benchmark", return_value=benchmark):
        with pytest.raises(BenchmarkError, match="higher-is-better"):
            optimizer_type(config)


@pytest.mark.parametrize("strategy", ["flap", "joint"])
def test_optimizers_reject_dynamic_lower_is_better_metric(tmp_path, strategy):
    benchmark = MagicMock()
    benchmark.name = "dynamic-task"
    benchmark.metric_name = "accuracy"
    benchmark.metric_direction = "higher"
    if strategy == "flap":
        config = FLAPConfig(output_dir=str(tmp_path / "dynamic-flap"))
        optimizer_type = FLAPOptimizer
    else:
        config = JointSweepConfig(output_dir=str(tmp_path / "dynamic-joint"))
        optimizer_type = JointIncrementalOptimizer

    def evaluate(**_kwargs):
        benchmark.metric_name = "perplexity"
        benchmark.metric_direction = "lower"
        return MagicMock()

    with patch.object(BenchmarkRegistry, "get_benchmark", return_value=benchmark):
        optimizer = optimizer_type(config)
    optimizer.benchmark.evaluate.side_effect = evaluate
    optimizer.model = object()
    optimizer.tokenizer = object()

    with pytest.raises(BenchmarkError, match="lower-is-better"):
        optimizer._evaluate_benchmark()


@pytest.mark.parametrize("tracker_type", [ExperimentTracker, JointExperimentTracker])
def test_tracker_persists_benchmark_identity_and_metric(tmp_path, tracker_type):
    tracker = tracker_type(
        str(tmp_path),
        benchmark_name="color-names",
        metric_name="exact_match",
    )
    record = {"candidate_id": "baseline"} if tracker_type is ExperimentTracker else {"trial_id": "baseline"}

    if tracker_type is ExperimentTracker:
        tracker.log_candidate(record)
        table = "iterations"
    else:
        tracker.log_trial(record)
        table = "trials"

    with sqlite3.connect(tracker.db_path) as connection:
        id_column = "candidate_id" if table == "iterations" else "trial_id"
        row = connection.execute(
            f"SELECT benchmark, benchmark_metric FROM {table} WHERE {id_column} = 'baseline'"
        ).fetchone()

    assert row == ("color-names", "exact_match")
