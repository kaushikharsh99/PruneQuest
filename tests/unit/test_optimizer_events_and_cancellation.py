"""Tests for Issue #109: live candidate events and cooperative cancellation across optimizers."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from prunequest.config import PruneQuestConfig
from prunequest.core.controller import SearchController
from prunequest.events import EventBus, EventCategory, EventPhase, check_cancelled, emit_event
from prunequest.flap.config import FLAPConfig
from prunequest.flap.core.optimizer import FLAPOptimizer
from prunequest.sweep.config import JointSweepConfig
from prunequest.sweep.optimizer import JointIncrementalOptimizer


def test_check_cancelled_and_emit_event_helpers():
    bus = EventBus("run_test")
    received = []
    bus.subscribe(received.append)

    ev = emit_event(bus, EventCategory.CANDIDATE_PROPOSED, EventPhase.SCREENING, {"candidate_index": 1})
    assert ev is not None
    assert len(received) == 1
    assert received[0].event_type == EventCategory.CANDIDATE_PROPOSED

    check_cancelled(lambda: False)
    with pytest.raises(KeyboardInterrupt, match="cancelled"):
        emit_event(bus, EventCategory.CANDIDATE_PROPOSED, EventPhase.SCREENING, cancel_check=lambda: True)


def test_search_controller_accepts_event_bus_and_cancels(tmp_path):
    cfg = PruneQuestConfig(output_dir=str(tmp_path))
    cfg.pruning.max_iterations = 2
    bus = EventBus("run_sc")
    events = []
    bus.subscribe(events.append)

    mock_adapter = MagicMock()
    mock_adapter.device = "cpu"
    mock_adapter.count_parameters.return_value = 1000
    mock_adapter.get_layers.return_value = [MagicMock(), MagicMock(), MagicMock(), MagicMock()]

    mock_bench = MagicMock()
    mock_bench.name = "gsm8k"
    mock_bench.metric_name = "accuracy"
    mock_bench.metric_direction = "higher"
    mock_bench.data_splits = {"calibration": [], "screening": [], "val": []}

    controller = SearchController(
        cfg,
        adapter=mock_adapter,
        benchmarks={"gsm8k": mock_bench},
        event_bus=bus,
        cancel_check=lambda: True,
    )
    controller.baseline_accuracy = 0.8
    controller.baseline_params = 1000
    controller.baselines = {"gsm8k": SimpleNamespace(accuracy=0.8)}

    with pytest.raises(KeyboardInterrupt):
        controller.run()


def test_flap_optimizer_accepts_event_bus_and_cancels(tmp_path):
    cfg = FLAPConfig(output_dir=str(tmp_path))
    bus = EventBus("run_flap")

    with patch("prunequest.flap.core.optimizer.BenchmarkRegistry.get_benchmark") as mock_get_bench:
        mock_bench = MagicMock()
        mock_bench.name = "gsm8k"
        mock_bench.metric_name = "accuracy"
        mock_bench.metric_direction = "higher"
        mock_get_bench.return_value = mock_bench

        opt = FLAPOptimizer(cfg, event_bus=bus, cancel_check=lambda: True)

    opt.initialize = MagicMock()
    opt.establish_baseline = MagicMock()
    opt.run_profiling = MagicMock()
    opt.baseline_accuracy = 0.8
    opt.baseline_loss = 1.0

    with pytest.raises(KeyboardInterrupt):
        opt.optimize(resume=False)


def test_jipo_optimizer_accepts_event_bus_and_cancels(tmp_path):
    cfg = JointSweepConfig(output_dir=str(tmp_path))
    bus = EventBus("run_jipo")

    with patch("prunequest.sweep.optimizer.BenchmarkRegistry.get_benchmark") as mock_get_bench:
        mock_bench = MagicMock()
        mock_bench.name = "gsm8k"
        mock_bench.metric_name = "accuracy"
        mock_bench.metric_direction = "higher"
        mock_get_bench.return_value = mock_bench

        opt = JointIncrementalOptimizer(cfg, event_bus=bus, cancel_check=lambda: True)

    opt.baseline_loss = 1.0
    opt.baseline_accuracy = 0.8
    opt.baseline_params = 1000
    opt.tracker.get_baseline = MagicMock(return_value={"accuracy": 0.8, "screening_loss": 1.0, "params_after": 1000})

    with pytest.raises(KeyboardInterrupt):
        opt.optimize(max_iterations=2, resume=False)
