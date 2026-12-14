"""
Unit tests for SearchController: baseline restoration, reload failure rejection, and retention enforcement.
"""

import tempfile
from unittest.mock import MagicMock, patch

import pytest
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from prunequest.config import PruneQuestConfig
from prunequest.models.qwen2 import Qwen2Adapter
from prunequest.benchmarks.base import EvaluationResult
from prunequest.core.controller import SearchController
from prunequest.core.tracking import ExperimentTracker


def create_synthetic_adapter():
    cfg = Qwen2Config(
        vocab_size=100,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=2,
        num_key_value_heads=1,
    )
    model = Qwen2ForCausalLM(cfg)
    adapter = Qwen2Adapter("synthetic", device="cpu")
    adapter.model = model
    adapter.tokenizer = MagicMock()
    return adapter


def test_controller_baseline_preservation_on_resume():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = PruneQuestConfig(output_dir=tmpdir)
        config.pruning.max_iterations = 1
        tracker = ExperimentTracker(tmpdir)

        # Pre-seed tracker with baseline and one accepted checkpoint
        tracker.log_iteration({
            "iteration_id": "baseline",
            "params_after": 1500000000,
            "accuracy": 0.95,
            "status": "baseline",
            "checkpoint_path": "original_model",
        })
        tracker.log_iteration({
            "iteration_id": "iter_1_layer_2",
            "params_after": 1400000000,
            "accuracy": 0.94,
            "status": "accepted",
            "checkpoint_path": "checkpoint_layers_3",
        })

        controller = SearchController(config=config, tracker=tracker)
        adapter = create_synthetic_adapter()
        controller.adapter = adapter

        dummy_eval = EvaluationResult(
            total=16,
            correct=15,
            accuracy=0.9375,
            records=[],
        )
        controller.benchmark.evaluate = MagicMock(return_value=dummy_eval)

        # Resume without running baseline
        with patch.object(controller, "run_baseline") as mock_baseline, \
             patch.object(controller.benchmark, "load_data", return_value={"calibration": []}) as mock_load_data, \
             patch.object(controller.tracker, "get_latest_accepted", return_value={"checkpoint_path": "dummy"}), \
             patch.object(controller.exporter, "export", return_value=tmpdir), \
             patch("prunequest.export.validation.SubprocessValidator.validate_checkpoint", return_value=(True, "ok")):
            with patch("os.path.exists", return_value=False):
                controller.run()
                # Ensure baseline was NOT re-evaluated, but restored from SQLite
                mock_baseline.assert_not_called()
                mock_load_data.assert_called_once()
                assert controller.baseline_accuracy == 0.95
                assert controller.baseline_params == 1500000000


def test_controller_rejects_on_reload_failure():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = PruneQuestConfig(output_dir=tmpdir)
        config.pruning.max_iterations = 1
        config.benchmark.split = "smoke"
        tracker = ExperimentTracker(tmpdir)

        controller = SearchController(config=config, tracker=tracker)
        adapter = create_synthetic_adapter()
        controller.adapter = adapter

        controller.baseline_accuracy = 1.0
        controller.baseline_params = adapter.count_parameters()

        dummy_eval = EvaluationResult(
            total=16,
            correct=16,
            accuracy=1.0,
            records=[],
        )
        controller.benchmark.evaluate = MagicMock(return_value=dummy_eval)

        # Mock subprocess reload validator to FAIL
        with patch("prunequest.export.validation.SubprocessValidator.validate_checkpoint", return_value=(False, "Corrupted tensor")):
            with patch.object(controller.exporter, "export", return_value=tmpdir):
                result = controller.run()

                assert "checkpoint_validation_failed" in result["status"]
                # Verify that rejection was recorded in SQLite
                df = tracker.get_history_dataframe()
                rejected = df[df["status"] == "rejected_reload_failed"]
                assert len(rejected) == 1
                assert "Corrupted tensor" in rejected.iloc[0]["rejection_reason"]


def test_controller_rejects_on_retention_failure():
    with tempfile.TemporaryDirectory() as tmpdir:
        config = PruneQuestConfig(output_dir=tmpdir)
        config.pruning.max_iterations = 1
        config.pruning.retain = 0.99
        config.benchmark.split = "dev"
        tracker = ExperimentTracker(tmpdir)

        controller = SearchController(config=config, tracker=tracker)
        adapter = create_synthetic_adapter()
        controller.adapter = adapter

        controller.baseline_accuracy = 1.0
        controller.baseline_params = adapter.count_parameters()

        # Screening passes, but Dev evaluation drops to 0.70 (below 0.99 threshold)
        screen_eval = EvaluationResult(
            total=16,
            correct=16,
            accuracy=1.0,
            records=[],
        )
        dev_eval = EvaluationResult(
            total=512,
            correct=358,
            accuracy=0.70,
            records=[],
        )

        def eval_side_effect(*args, **kwargs):
            if kwargs.get("split_name") in ("screening", "smoke"):
                return screen_eval
            return dev_eval

        controller.benchmark.evaluate = MagicMock(side_effect=eval_side_effect)

        result = controller.run()
        assert "retention" in result["status"]

        df = tracker.get_history_dataframe()
        rejected = df[df["status"] == "rejected_retention_failed"]
        assert len(rejected) == 1
        assert "Rejected layer" in rejected.iloc[0]["operation_description"]
        # Model should have rolled back to 4 layers
        assert len(controller.adapter.get_layers()) == 4



@pytest.mark.parametrize("accepted_checkpoint", [False, True])
def test_resume_preserves_model_and_forwards_progress(tmp_path, accepted_checkpoint):
    config = PruneQuestConfig(output_dir=str(tmp_path))
    config.model.model_id = "example/remote-model"
    tracker = ExperimentTracker(str(tmp_path))
    tracker.log_iteration({
        "iteration_id": "baseline",
        "params_after": 1000,
        "accuracy": 0.91,
        "status": "baseline",
        "checkpoint_path": config.model.model_id,
    })
    checkpoint_path = tmp_path / "checkpoint"
    if accepted_checkpoint:
        checkpoint_path.mkdir()
        tracker.log_iteration({
            "iteration_id": "iter_1_layer_2",
            "params_after": 850,
            "accuracy": 0.9,
            "status": "accepted",
            "checkpoint_path": str(checkpoint_path),
        })

    base_adapter = MagicMock()
    saved_adapter = MagicMock()
    controller = SearchController(config=config, tracker=tracker, adapter=base_adapter)
    progress_callback = MagicMock()
    with (
        patch.object(controller, "run") as run,
        patch("prunequest.core.controller.ModelRegistry.get_adapter", return_value=saved_adapter) as get_adapter,
        patch("prunequest.core.controller.SubprocessValidator.validate_checkpoint", return_value=(True, "ok")) as validate,
    ):
        assert controller.resume(progress_callback=progress_callback) is run.return_value

    run.assert_called_once_with(progress_callback=progress_callback)
    assert controller.baseline_accuracy == 0.91
    assert controller.baseline_params == 1000
    assert config.model.model_id == "example/remote-model"
    if accepted_checkpoint:
        validate.assert_called_once_with(str(checkpoint_path), device="cpu")
        assert get_adapter.call_args.kwargs["model_id_or_path"] == str(checkpoint_path)
        saved_adapter.load.assert_called_once()
        base_adapter.load.assert_not_called()
    else:
        validate.assert_not_called()
        get_adapter.assert_not_called()
        base_adapter.load.assert_called_once()


def test_multibenchmark_run_baseline_logs_root_for_resume(tmp_path):
    config = PruneQuestConfig(output_dir=str(tmp_path))
    config.benchmark.split = "smoke"
    tracker = ExperimentTracker(str(tmp_path))

    bench_a = MagicMock()
    bench_a.name = "bench_a"
    bench_a.data_splits = {}
    bench_a.evaluate.return_value = EvaluationResult(total=4, correct=4, accuracy=1.0, records=[])

    bench_b = MagicMock()
    bench_b.name = "bench_b"
    bench_b.data_splits = {}
    bench_b.evaluate.return_value = EvaluationResult(total=4, correct=2, accuracy=0.5, records=[])

    adapter = create_synthetic_adapter()
    controller = SearchController(
        config=config,
        adapter=adapter,
        benchmarks=[bench_a, bench_b],
        tracker=tracker,
    )
    adapter.load = MagicMock(return_value=(adapter.model, adapter.tokenizer))

    root_record = controller.run_baseline()
    assert root_record["iteration_id"] == "baseline"
    stored_baseline = tracker.get_baseline()
    assert stored_baseline is not None
    assert stored_baseline["iteration_id"] == "baseline"
    assert stored_baseline["accuracy"] == 1.0


def test_resume_loads_calibration_splits_when_empty(tmp_path):
    config = PruneQuestConfig(output_dir=str(tmp_path))
    config.pruning.max_iterations = 1
    config.benchmark.split = "smoke"
    tracker = ExperimentTracker(str(tmp_path))
    tracker.log_iteration({
        "iteration_id": "baseline",
        "params_after": 1000,
        "accuracy": 1.0,
        "status": "baseline",
        "checkpoint_path": config.model.model_id,
    })

    adapter = create_synthetic_adapter()
    adapter.load = MagicMock(return_value=(adapter.model, adapter.tokenizer))

    bench = MagicMock()
    bench.name = "gsm8k"
    bench.data_splits = {}

    def populate_splits():
        bench.data_splits = {
            "calibration": [MagicMock(question="q1")],
            "smoke": [MagicMock(question="q2")],
        }
        return bench.data_splits

    bench.load_data.side_effect = populate_splits
    bench.evaluate.return_value = EvaluationResult(total=1, correct=1, accuracy=1.0, records=[])

    controller = SearchController(config=config, adapter=adapter, benchmarks=[bench], tracker=tracker)
    with (
        patch.object(controller.pruner, "analyze", return_value={"layer_rankings": [{"layer_idx": 1, "score": 0.1}]}) as mock_analyze,
        patch.object(controller.exporter, "export", return_value=str(tmp_path)),
        patch("prunequest.export.validation.SubprocessValidator.validate_checkpoint", return_value=(True, "ok")),
    ):
        controller.resume()

    bench.load_data.assert_called_once()
    assert len(mock_analyze.call_args.kwargs["calibration_samples"]) == 1


def test_controller_rollback_preserves_layer_types_and_uses_get_layers(tmp_path):
    from types import SimpleNamespace
    import torch.nn as nn

    config = PruneQuestConfig(output_dir=str(tmp_path))
    config.pruning.max_iterations = 1
    config.pruning.retain = 0.99
    config.benchmark.split = "dev"
    tracker = ExperimentTracker(str(tmp_path))

    # Build a minimal model whose layers live on model.layers (not model.model.layers)
    # and has hybrid layer_types.
    adapter = create_synthetic_adapter()
    raw_layers = nn.ModuleList(list(adapter.model.model.layers))
    hybrid_types = ["sliding_attention", "full_attention", "sliding_attention", "full_attention"]
    alt_model = SimpleNamespace(
        layers=raw_layers,
        config=SimpleNamespace(
            num_hidden_layers=4,
            layer_types=list(hybrid_types),
            vocab_size=100,
        ),
    )

    def prune_layer_fn(idx):
        del raw_layers[idx]
        alt_model.config.num_hidden_layers = len(raw_layers)
        del alt_model.config.layer_types[idx]
        return 400, 300

    alt_adapter = MagicMock()
    alt_adapter.model = alt_model
    alt_adapter.tokenizer = MagicMock()
    alt_adapter.device = "cpu"
    alt_adapter.get_layers.side_effect = lambda: raw_layers
    alt_adapter.prune_layer.side_effect = prune_layer_fn
    alt_adapter.validate_architecture.return_value = (True, None)

    bench = MagicMock()
    bench.name = "gsm8k"
    bench.data_splits = {"calibration": [], "smoke": []}
    bench.evaluate.side_effect = lambda **kw: (
        EvaluationResult(total=16, correct=16, accuracy=1.0, records=[])
        if kw.get("split_name") in ("screening", "smoke")
        else EvaluationResult(total=16, correct=8, accuracy=0.5, records=[])
    )

    controller = SearchController(config=config, adapter=alt_adapter, benchmarks=[bench], tracker=tracker)
    controller.baseline_accuracy = 1.0
    controller.baseline_params = 400

    result = controller.run()
    assert "retention" in result["status"]
    assert len(raw_layers) == 4
    assert alt_model.config.layer_types == hybrid_types


def test_controller_uses_benchmark_metric_for_default_constraints(tmp_path):
    config = PruneQuestConfig(output_dir=str(tmp_path))
    config.pruning.retain = 0.9
    bench = MagicMock(metric_name="perplexity", metric_direction="lower")
    bench.name = "text"
    controller = SearchController(config=config, adapter=MagicMock(), benchmarks=[bench])
    spec = controller.constraints.constraints["text"]
    assert spec.name == "perplexity"
    assert not spec.higher_is_better
    assert spec.check(8.0, 10.0)[0]
    assert not spec.check(12.5, 10.0)[0]


def test_controller_uses_metric_resolved_during_evaluation(tmp_path):
    config = PruneQuestConfig(output_dir=str(tmp_path))
    config.pruning.max_iterations = 1
    config.pruning.max_candidates = 2
    config.benchmark.split = "dev"
    adapter = create_synthetic_adapter()
    controller = SearchController(config=config, adapter=adapter)
    controller.baseline_accuracy = 10.0
    controller.baseline_params = adapter.count_parameters()

    # Like LM Eval, resolve the metric when the first scores arrive.
    scores = iter([8.0, 9.0, 12.5])

    def evaluate(**kwargs):
        controller.benchmark.metric_name = "perplexity"
        controller.benchmark.metric_direction = "lower"
        return EvaluationResult(total=16, correct=0, accuracy=next(scores))

    controller.benchmark.evaluate = evaluate
    rankings = [{"layer_idx": 1, "score": 0.1}, {"layer_idx": 2, "score": 0.2}]
    with patch.object(controller.pruner, "analyze", return_value={"layer_rankings": rankings}):
        result = controller.run()

    assert "perplexity 12.5000 > max allowed" in result["status"]
    rejected = controller.tracker.get_history_dataframe().iloc[-1]
    assert rejected["iteration_id"] == "iter_1_prune_layer_1"
    assert rejected["accuracy_retention_pct"] == 80.0
