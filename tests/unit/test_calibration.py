"""CPU-only calibration and integration regressions."""

import math
import random
from unittest.mock import MagicMock

import pytest

from prunequest.benchmarks.base import EvaluationResult
from prunequest.benchmarks.calibration import binary_calibration_metrics
from prunequest.benchmarks.constraints import ConstraintSuite, MetricSpec
from prunequest.config import PruneQuestConfig
from prunequest.core.controller import SearchController
from prunequest.core.tracking import ExperimentTracker
from prunequest.exceptions import BenchmarkError
from tests.unit.test_controller import create_synthetic_adapter


@pytest.mark.parametrize(
    "probabilities,outcomes,bins,expected",
    [
        ([0.5] * 4, [1, 1, 0, 0], 10, (0.0, 0.25)),
        ([0.75] * 4, [1, 1, 0, 0], 10, (0.25, 0.3125)),
        ([0, 1], [0, 1], 10, (0.0, 0.0)),
        ([0, 1], [1, 0], 10, (1.0, 1.0)),
        ([0.25, 0.5, 0.75, 1], [0, 1, 1, 1], 4, (0.25, 0.09375)),
        ([0, 1], [1, 0], 1, (0.0, 1.0)),
    ],
)
def test_binary_calibration_examples(probabilities, outcomes, bins, expected):
    result = binary_calibration_metrics(probabilities, outcomes, n_bins=bins)
    assert result == pytest.approx(dict(zip(("ece", "brier"), expected)))


@pytest.mark.parametrize("p,y,bins", [
    ([], [], 10), ([0.1], [], 10), ([], [0], 10),
    ([float("nan")], [0], 10), ([float("inf")], [1], 10),
    ([-0.1], [0], 10), ([1.1], [1], 10), (["0.5"], [1], 10),
    ([0.5], [2], 10), ([0.5], [float("nan")], 10), ([0.5], ["1"], 10),
    ([0.5], [1], 0), ([0.5], [1], -1), ([0.5], [1], 1.5), ([0.5], [1], True),
])
def test_invalid_calibration_inputs(p, y, bins):
    with pytest.raises(ValueError):
        binary_calibration_metrics(p, y, n_bins=bins)


def test_randomized_calibration_against_independent_bin_oracle():
    rng = random.Random(192)
    for _ in range(300):
        n, bins = rng.randint(1, 256), rng.choice([1, 2, 4, 8, 16])
        p = [rng.choice([0.0, 1.0, rng.random()]) for _ in range(n)]
        y = [rng.randrange(2) for _ in p]
        total_gap = 0.0
        for i in range(bins):
            rows = [(a, b) for a, b in zip(p, y)
                    if i / bins <= a < (i + 1) / bins or (i == bins - 1 and a == 1)]
            if rows:
                total_gap += len(rows) * abs(sum(a for a, _ in rows) / len(rows)
                                             - sum(b for _, b in rows) / len(rows))
        result = binary_calibration_metrics(iter(p), iter(y), n_bins=bins)
        assert result["ece"] == pytest.approx(total_gap / n, abs=1e-14)
        assert result["brier"] == pytest.approx(sum((a-b)**2 for a, b in zip(p, y)) / n, abs=1e-14)


def test_metrics_defaults_and_positional_compatibility():
    first = EvaluationResult(1, 1, 1.0, [], 2, 3.0, 4.0, 5.0)
    second = EvaluationResult(1, 1, 1.0)
    first.metrics["ece"] = 0.0
    assert second.metrics == {}
    assert first.peak_vram_gb == 5.0


@pytest.mark.parametrize("candidate,expected", [
    (0.0, True), (0.01, True), (0.02, True), (0.02001, False),
    (float("nan"), False), (float("inf"), False),
])
def test_zero_baseline_additive_tolerance(candidate, expected):
    spec = MetricSpec(name="ece", higher_is_better=False, absolute_tolerance=0.02, max_threshold=0.02)
    assert spec.check(candidate, 0.0)[0] is expected


def test_absolute_cap_is_conjunctive_and_legacy_relative_unchanged():
    spec = MetricSpec(name="brier", higher_is_better=False, absolute_tolerance=0.1, max_threshold=0.15)
    assert not spec.check(0.16, 0.1)[0]
    strict = MetricSpec(name="ece", higher_is_better=False, max_threshold=0.02)
    assert not strict.check(0.01, 0.0)[0]


@pytest.mark.parametrize("kwargs", [
    {"higher_is_better": True, "absolute_tolerance": 0.01},
    {"higher_is_better": False, "absolute_tolerance": -1},
    {"higher_is_better": False, "absolute_tolerance": math.nan},
    {"higher_is_better": False, "absolute_tolerance": math.inf},
    {"higher_is_better": False, "absolute_tolerance": 0.01, "allowed_degradation": 0.1},
])
def test_invalid_absolute_tolerance(kwargs):
    with pytest.raises(ValueError):
        MetricSpec(**kwargs)


def result(accuracy=1.0, **metrics):
    return EvaluationResult(10, round(accuracy*10), accuracy, metrics=metrics)


def guardrails():
    suite = ConstraintSuite()
    suite.add_guardrail("gsm8k", MetricSpec("ece", False, absolute_tolerance=0.02))
    suite.add_guardrail("gsm8k", MetricSpec("brier", False, absolute_tolerance=0.03))
    return suite


@pytest.mark.parametrize("candidate,passed", [
    (result(ece=0.01, brier=0.02), True),
    (result(ece=0.03, brier=0.02), False),
    (result(ece=0.01, brier=0.04), False),
    (result(accuracy=0.5, ece=0, brier=0), False),
    (result(brier=0.02), False),
    (result(ece=float("nan"), brier=0.02), False),
    (result(ece=-0.01, brier=0.02), False),
    (result(ece=0.01, brier=1.1), False),
])
def test_guardrails_do_not_replace_primary(candidate, passed):
    suite = guardrails()
    suite.add_constraint("gsm8k", MetricSpec(retention=0.9))
    baseline = result(ece=0, brier=0)
    actual, details = suite.check_all({"gsm8k": candidate}, {"gsm8k": baseline})
    assert actual is passed
    assert details["gsm8k"]["candidate_score"] == candidate.accuracy
    assert details["gsm8k"]["retention_pct"] == candidate.accuracy * 100
    assert set(details["gsm8k"]["guardrails"]) == {"ece", "brier"}


def test_missing_calibration_and_legacy_aliases():
    suite = guardrails()
    assert suite.missing_calibration_baselines({"gsm8k": result()}) == ["gsm8k.brier", "gsm8k.ece"]
    assert not suite.check_all({"gsm8k": result(ece=0, brier=0)}, {"gsm8k": result()})[0]
    direct = ConstraintSuite({"gsm8k": MetricSpec("ece", False)})
    assert not direct.check_all({"gsm8k": result()}, {"gsm8k": result()})[0]
    legacy = ConstraintSuite({"text": MetricSpec("perplexity", False)})
    assert legacy.check_all({"text": result(8)}, {"text": result(10)})[0]
    named = ConstraintSuite({"text": MetricSpec("other", True)})
    assert named.check_all({"text": result(other=0.9)}, {"text": result(other=0.8)})[0]
    assert not named.check_all({"text": result(other=0.9)}, {"text": result()})[0]


@pytest.mark.parametrize("spec", [
    MetricSpec("ece"), MetricSpec("unknown", False),
    MetricSpec("ece", False, max_threshold=math.nan), MetricSpec("ece", False, max_threshold=1.1),
    MetricSpec("ece", False, allowed_degradation=-0.1),
])
def test_invalid_guardrail_configuration(spec):
    with pytest.raises(ValueError):
        ConstraintSuite().add_guardrail("gsm8k", spec)


def make_controller(tmp_path):
    config = PruneQuestConfig(output_dir=str(tmp_path))
    config.pruning.max_iterations = 1
    config.benchmark.split = "dev"
    adapter = create_synthetic_adapter()
    controller = SearchController(config=config, adapter=adapter, constraints=guardrails())
    controller.adapter.load = MagicMock(return_value=(adapter.model, adapter.tokenizer))
    return controller


def test_controller_cold_calibration_failure_rolls_back(tmp_path):
    controller = make_controller(tmp_path)
    assert "gsm8k" in controller.constraints.constraints
    baseline = result(ece=0, brier=0)
    candidate = result(ece=0.2, brier=0.25)
    controller.benchmark.evaluate = MagicMock(return_value=baseline)
    controller.run_baseline()
    controller.benchmark.evaluate = MagicMock(return_value=candidate)
    controller.exporter.export = MagicMock()
    actual = controller.run()
    assert "retention_constraint_failed" in actual["status"]
    assert len(controller.adapter.get_layers()) == 4
    controller.exporter.export.assert_not_called()
    rejected = controller.tracker.get_history_dataframe().query("status == 'rejected_retention_failed'")
    assert len(rejected) == 1
    assert rejected.iloc[0]["accuracy_retention_pct"] == 100
    assert "ece" in rejected.iloc[0]["rejection_reason"]


@pytest.mark.parametrize("warm", [False, True])
def test_controller_scalar_cache_or_resume_fails_before_pruning(tmp_path, warm):
    controller = make_controller(tmp_path)
    controller.benchmark.evaluate = MagicMock(side_effect=AssertionError("must not recompute"))
    controller.pruner.analyze = MagicMock(side_effect=AssertionError("must not prune"))
    if warm:
        with pytest.raises(BenchmarkError, match="Scalar cached baselines"):
            controller.run_baseline(cached_baseline={"accuracy": 1, "original_parameters": 100, "sample_size": 10})
        controller.benchmark.evaluate.assert_not_called()
        controller.pruner.analyze.assert_not_called()
        return
    else:
        tracker = ExperimentTracker(str(tmp_path))
        tracker.log_iteration({"iteration_id": "baseline", "params_after": 100, "accuracy": 1,
                               "status": "baseline", "checkpoint_path": "original_model"})
    with pytest.raises(BenchmarkError, match="Missing or invalid calibration baseline metrics"):
        controller.run()
    controller.benchmark.evaluate.assert_not_called()
    controller.pruner.analyze.assert_not_called()

def test_controller_resume_guardrails_before_loading_model(tmp_path):
    controller = make_controller(tmp_path)
    controller.adapter.load = MagicMock(side_effect=AssertionError("must not reload"))
    with pytest.raises(BenchmarkError, match="Resuming scalar-only persisted baselines"):
        controller.resume()
    controller.adapter.load.assert_not_called()


def test_calibration_split_mismatch_rejected(tmp_path):
    controller = make_controller(tmp_path)
    controller.benchmark.evaluate = MagicMock(return_value=result(ece=0, brier=0))
    controller.run_baseline(split="smoke")
    controller.pruner.analyze = MagicMock()
    with pytest.raises(BenchmarkError, match="same acceptance split"):
        controller.run()
    controller.pruner.analyze.assert_not_called()


def test_bin_boundary_and_neighbours():
    edge = 0.9
    p = [math.nextafter(edge, 0.0), edge, math.nextafter(edge, 1.0)]
    actual = binary_calibration_metrics(p, [0, 1, 1], n_bins=10)
    assert actual["ece"] == pytest.approx((p[0] + 2 - p[1] - p[2]) / 3)


@pytest.mark.parametrize("candidate,accept", [
    (result(ece=0.01, brier=0.02), True),
    (result(brier=0.02), False),
    (result(accuracy=0.8, ece=0.01, brier=0.02), False),
])
def test_controller_guardrails_accept_or_rollback(tmp_path, candidate, accept):
    controller = make_controller(tmp_path)
    controller.benchmark.evaluate = MagicMock(return_value=result(ece=0, brier=0))
    controller.run_baseline()
    controller.benchmark.evaluate = MagicMock(return_value=candidate)
    controller.config.hardware.cpu_offload_validation = False
    controller.exporter.export = MagicMock(return_value=str(tmp_path))
    controller.run()
    if accept:
        assert len(controller.adapter.get_layers()) == 3
        controller.exporter.export.assert_called_once()
        metadata = controller.exporter.export.call_args.kwargs["metadata"]
        assert metadata["retention_pct"] == 100
        assert metadata["multi_benchmark_details"]["gsm8k"]["guardrails"]["ece"]["passed"]
    else:
        assert len(controller.adapter.get_layers()) == 4
        controller.exporter.export.assert_not_called()


def test_guardrail_retains_default_primary_with_other_explicit_constraint(tmp_path):
    config = PruneQuestConfig(output_dir=str(tmp_path))
    suite = guardrails()
    suite.add_constraint("other", MetricSpec("perplexity", False))
    controller = SearchController(config=config, adapter=create_synthetic_adapter(), constraints=suite)
    assert controller.constraints.constraints["gsm8k"].name == controller.benchmark.metric_name
    assert controller.constraints.constraints["other"].name == "perplexity"

@pytest.mark.parametrize("candidate_total,baseline_total", [(0, 0), (1, 2), (2, 1)])
def test_calibration_requires_matching_nonempty_counts(candidate_total, baseline_total):
    suite = guardrails()
    candidate = EvaluationResult(candidate_total, 0, 0, metrics={"ece": 0, "brier": 0})
    baseline = EvaluationResult(baseline_total, 0, 0, metrics={"ece": 0, "brier": 0})
    assert not suite.check_all({"gsm8k": candidate}, {"gsm8k": baseline})[0]
