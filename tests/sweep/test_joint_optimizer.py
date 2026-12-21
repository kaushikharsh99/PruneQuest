"""
Unit tests for Joint Incremental Pruning Optimizer (JIPO) and Full Sweep Engine.
"""

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, patch
import pytest
import torch
import torch.nn as nn
from transformers import PreTrainedModel, PretrainedConfig

from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.sweep.config import JointSweepConfig, JointPruningConfig
from prunequest.sweep.state import JointStateManager
from prunequest.sweep.optimizer import JointIncrementalOptimizer, JointCandidate
from prunequest.sweep.tracker import JointExperimentTracker
from prunequest.flap.allocation import AllocationPlan


class DummyMLP(nn.Module):
    def __init__(self, hidden_size=64, intermediate_size=128):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)


class DummyDecoderLayer(nn.Module):
    def __init__(self, hidden_size=64, intermediate_size=128, layer_idx=0):
        super().__init__()
        self.layer_idx = layer_idx
        self.self_attn = nn.Module()
        self.self_attn.layer_idx = layer_idx
        self.mlp = DummyMLP(hidden_size, intermediate_size)


class DummyModel(PreTrainedModel):
    config_class = PretrainedConfig

    def __init__(self, num_layers=4, hidden_size=64, intermediate_size=128):
        config = PretrainedConfig(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_hidden_layers=num_layers,
            layer_types=["full_attention"] * num_layers,
        )
        super().__init__(config)
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([
            DummyDecoderLayer(hidden_size, intermediate_size, i)
            for i in range(num_layers)
        ])

    def forward(self, input_ids=None, attention_mask=None, output_hidden_states=False, **kwargs):
        """Minimal forward pass that exercises every layer MLP so FLAP hooks fire."""
        if isinstance(input_ids, torch.Tensor) and input_ids.dim() >= 2:
            batch, seq_len = input_ids.shape[0], input_ids.shape[1]
        else:
            batch, seq_len = 1, 8
        hidden = torch.zeros(batch, seq_len, self.config.hidden_size)
        hidden_states = [hidden]
        for layer in self.model.layers:
            mlp = getattr(layer, "mlp", None)
            if mlp is not None:
                hidden = mlp.down_proj(mlp.up_proj(hidden))
            hidden_states.append(hidden)
        return SimpleNamespace(
            last_hidden_state=hidden,
            hidden_states=hidden_states if output_hidden_states else None,
        )


@pytest.mark.parametrize("loss", [None, float("nan"), float("inf"), -float("inf")])
def test_joint_rejects_nonfinite_new_baseline(tmp_path, loss):
    optimizer = JointIncrementalOptimizer(JointSweepConfig(output_dir=str(tmp_path)))
    with patch("prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss") as screen, \
         patch.object(optimizer, "_evaluate_benchmark") as evaluate:
        screen.return_value = type("ScreenResult", (), {"loss": loss})()
        with pytest.raises(ValueError, match="(?i)baseline screening loss"):
            optimizer.run_baseline()
        evaluate.assert_not_called()


@pytest.mark.parametrize("loss", [None, float("nan"), float("inf"), -float("inf")])
def test_joint_and_fallback_reject_nonfinite_candidates(tmp_path, loss):
    cfg = JointSweepConfig(output_dir=str(tmp_path), pruning=JointPruningConfig(max_iterations=1, min_remaining_layers=2))
    optimizer = JointIncrementalOptimizer(cfg)
    optimizer.model = DummyModel(num_layers=4, hidden_size=32, intermediate_size=64)
    optimizer.tokenizer = MagicMock()
    optimizer.screening_samples = [MagicMock()]
    optimizer.acceptance_samples = [MagicMock()]
    optimizer.baseline_accuracy = 0.8
    optimizer.baseline_loss = 1.0
    optimizer.baseline_params = sum(p.numel() for p in optimizer.model.parameters())
    optimizer.active_channels = {i: list(range(64)) for i in range(4)}
    optimizer.cached_block_scores = [{"layer_idx": 1, "score": 0.05}]
    optimizer.cached_flap_scores = {i: torch.ones(64) for i in range(4)}
    optimizer.profiles_valid = True
    with patch("prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss") as screen, \
         patch.object(optimizer, "_evaluate_benchmark") as evaluate:
        screen.return_value = type("ScreenResult", (), {"loss": loss})()
        optimizer.optimize(max_iterations=1)
        evaluate.assert_not_called()
        assert screen.call_count >= 2
    assert optimizer.tracker.get_summary_metrics()["evaluations_saved_by_screening"] >= 2
    reloaded = JointExperimentTracker(str(tmp_path))
    rejected = [r for r in reloaded.records if r["status"] == "rejected_screen"]
    assert {r["action_type"] for r in rejected} >= {"joint", "flap_only"}
    assert all(r["screening_loss"] is None for r in rejected)
    assert all(r["rejection_reason"] == "Screening loss is non-finite" for r in rejected)


@pytest.mark.parametrize("loss", [None, float("nan"), float("inf"), -float("inf")])
def test_joint_rejects_nonfinite_stored_baseline(tmp_path, loss):
    optimizer = JointIncrementalOptimizer(JointSweepConfig(output_dir=str(tmp_path)))
    optimizer.baseline_loss = 1.0
    baseline = {"screening_loss": loss, "accuracy": 1.0, "params_after": 100}
    with patch.object(optimizer.tracker, "get_baseline", return_value=baseline):
        with pytest.raises(ValueError, match="(?i)baseline screening loss"):
            optimizer.optimize(max_iterations=1)


def test_zero_baseline_is_not_recomputed_on_candidate(tmp_path):
    optimizer = JointIncrementalOptimizer(JointSweepConfig(output_dir=str(tmp_path)))
    optimizer.baseline_loss = 0.0
    optimizer.model = MagicMock()
    optimizer.screening_samples = [MagicMock()]
    with patch("prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss") as screen:
        assert optimizer._get_screening_loss_threshold() == optimizer.config.pruning.screening_loss_margin
        screen.assert_not_called()


def test_joint_state_manager_backup_restore():
    model = DummyModel(num_layers=4, hidden_size=32, intermediate_size=64)
    init_params = sum(p.numel() for p in model.parameters())
    assert len(model.model.layers) == 4

    active_channels = {i: list(range(64)) for i in range(4)}
    backup = JointStateManager.backup_state(model, active_channels=active_channels)

    # 1. Apply Block removal
    removed_params = JointStateManager.remove_block(model, 1)
    assert len(model.model.layers) == 3
    assert model.config.num_hidden_layers == 3
    assert removed_params > 0

    # 2. Apply FLAP slicing on remaining layers
    keep_indices = list(range(32))  # Prune half the channels
    plan = AllocationPlan(
        prune_indices={i: list(range(32, 64)) for i in range(3)},
        keep_indices={i: keep_indices for i in range(3)},
        channels_removed_per_layer={i: 32 for i in range(3)},
        total_channels_removed=32 * 3,
        target_ratio=0.5,
    )
    sliced_params = JointStateManager.slice_mlp_channels(model, plan)
    assert sliced_params > 0
    assert model.model.layers[0].mlp.gate_proj.out_features == 32

    # 3. Restore state
    JointStateManager.restore_state(model, backup, active_channels_ref=active_channels)
    assert len(model.model.layers) == 4
    assert model.config.num_hidden_layers == 4
    assert model.model.layers[0].mlp.gate_proj.out_features == 64
    assert sum(p.numel() for p in model.parameters()) == init_params
    assert [layer.layer_idx for layer in model.model.layers] == [0, 1, 2, 3]


def test_joint_candidate_utility():
    cand = JointCandidate(
        candidate_type="joint",
        block_idx=1,
        plan=None,
        estimated_params_removed=10_000_000,
        predicted_loss=0.02,
    )
    score = cand.compute_utility()
    assert score > 0
    # Bytes saved = 10,000,000 * 2 = 20,000,000; score approx 20,000,000 / 0.0201
    assert score > 900_000_000


def test_tracker_pareto_and_savings(tmp_path):
    tracker = JointExperimentTracker(str(tmp_path))

    # Log trials
    tracker.log_trial({
        "trial_id": "trial_1",
        "params_after": 1_400_000_000,
        "accuracy": 0.85,
        "status": "accepted",
        "checkpoint_path": "ckpt_1",
    })
    tracker.record_joint_evaluation_savings()
    tracker.record_screening_rejection_savings()
    tracker.record_full_evaluation()

    # Second trial with fewer params and higher accuracy (dominates trial_1)
    tracker.log_trial({
        "trial_id": "trial_2",
        "params_after": 1_350_000_000,
        "accuracy": 0.86,
        "status": "accepted",
        "checkpoint_path": "ckpt_2",
    })

    best = tracker.get_best_pareto_checkpoint()
    assert best["trial_id"] == "trial_2"

    metrics = tracker.get_summary_metrics()
    assert metrics["evaluations_saved_by_joint"] == 1
    assert metrics["evaluations_saved_by_screening"] == 1
    assert metrics["total_evaluations_saved"] == 2
    assert metrics["full_evaluations_executed"] == 1


def test_joint_optimizer_workflow(tmp_path):
    cfg = JointSweepConfig(
        output_dir=str(tmp_path / "sweep_run"),
        pruning=JointPruningConfig(
            max_iterations=1,
            initial_flap_ratio=0.01,
            retention=0.99,
            min_remaining_layers=2,
        ),
    )

    optimizer = JointIncrementalOptimizer(cfg)
    optimizer.model = DummyModel(num_layers=4, hidden_size=32, intermediate_size=64)
    optimizer.tokenizer = MagicMock()
    optimizer.screening_samples = [MagicMock()]
    optimizer.acceptance_samples = [MagicMock()]
    optimizer.calibration_samples = [MagicMock()]
    optimizer.baseline_accuracy = 0.80
    optimizer.baseline_loss = 1.0
    optimizer.baseline_params = sum(p.numel() for p in optimizer.model.parameters())
    optimizer.active_channels = {i: list(range(64)) for i in range(4)}

    # Mock cached profiles
    optimizer.cached_block_scores = [{"layer_idx": 1, "score": 0.05}]
    optimizer.cached_flap_scores = {i: torch.ones(64) for i in range(4)}
    optimizer.profiles_valid = True

    # Mock screening to pass and GSM8K to pass (Joint Accepted)
    with patch("prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss") as mock_screen:
        mock_screen.return_value = type("ScreenRes", (), {"loss": 1.05})()
        with patch.object(optimizer.benchmark, "evaluate") as mock_eval:
            mock_eval.return_value = type("EvalRes", (), {"accuracy": 0.80, "total_time_sec": 1.0})()
            with patch("prunequest.sweep.optimizer.CheckpointExporter.export_model"):
                with patch("prunequest.sweep.optimizer.CheckpointValidator.validate", return_value=(True, "OK")):
                    summary = optimizer.optimize(max_iterations=1)

    assert summary["status"] == "completed"
    assert summary["total_blocks_removed"] == 1
    assert summary["metrics"]["evaluations_saved_by_joint"] == 1


def test_joint_optimizer_block_failure_lock_and_cumulative_flap(tmp_path):
    cfg = JointSweepConfig(
        output_dir=str(tmp_path / "sweep_run_fallback"),
        pruning=JointPruningConfig(
            max_iterations=2,
            max_consecutive_block_failures=1,
            initial_flap_ratio=0.05,
            retention=0.95,
            min_remaining_layers=2,
            maximum_total_flap_ratio=0.20,
        ),
    )

    optimizer = JointIncrementalOptimizer(cfg)
    optimizer.model = DummyModel(num_layers=4, hidden_size=32, intermediate_size=64)
    optimizer.tokenizer = MagicMock()
    optimizer.screening_samples = [MagicMock()]
    optimizer.acceptance_samples = [MagicMock()]
    optimizer.calibration_samples = [MagicMock()]
    optimizer.baseline_accuracy = 0.80
    optimizer.baseline_loss = 1.0
    optimizer.baseline_params = sum(p.numel() for p in optimizer.model.parameters())
    optimizer.active_channels = {i: list(range(64)) for i in range(4)}

    # Mock cached profiles
    optimizer.cached_block_scores = [{"layer_idx": 1, "score": 0.05}]
    optimizer.cached_flap_scores = {i: torch.arange(64, dtype=torch.float32) for i in range(4)}
    optimizer.profiles_valid = True

    eval_call_count = 0

    def mock_eval_fn(*args, **kwargs):
        nonlocal eval_call_count
        eval_call_count += 1
        # Call 1: Joint in iter 1 -> Fails retention (accuracy 0.40, retention 50%)
        if eval_call_count == 1:
            return type("EvalRes", (), {"accuracy": 0.40, "total_time_sec": 1.0})()
        # Call 2: FLAP-only in iter 1 -> Passes retention (accuracy 0.78, retention 97.5%)
        elif eval_call_count == 2:
            return type("EvalRes", (), {"accuracy": 0.78, "total_time_sec": 1.0})()
        # Call 3: FLAP-only in iter 2 -> Passes retention (accuracy 0.77, retention 96.25%)
        elif eval_call_count == 3:
            return type("EvalRes", (), {"accuracy": 0.77, "total_time_sec": 1.0})()
        return type("EvalRes", (), {"accuracy": 0.76, "total_time_sec": 1.0})()

    with patch("prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss") as mock_screen:
        mock_screen.return_value = type("ScreenRes", (), {"loss": 1.05})()
        with patch.object(optimizer.benchmark, "evaluate", side_effect=mock_eval_fn):
            with patch("prunequest.sweep.optimizer.CheckpointExporter.export_model"):
                with patch("prunequest.sweep.optimizer.CheckpointValidator.validate", return_value=(True, "OK")):
                    summary = optimizer.optimize(max_iterations=2)

    # In Iteration 1: Joint failed, block 1 locked out, block pruning exhausted
    assert 1 in optimizer.failed_block_indices
    assert optimizer.block_pruning_exhausted is True
    assert optimizer.total_blocks_removed == 0

    # In Iteration 1: FLAP 5% applied. In Iteration 2: FLAP 5% applied (cumulative 10%)
    assert abs(optimizer.total_flap_ratio_applied - 0.10) < 1e-5
    assert summary["status"] == "completed"

    # Verify cumulative parameters tracking
    accepted_trials = [r for r in optimizer.tracker.records if r.get("status") == "accepted" and r.get("action_type") != "baseline"]
    assert len(accepted_trials) == 2
    assert accepted_trials[0]["params_removed"] > 0
    first, second = accepted_trials
    assert first["params_before"] == optimizer.baseline_params
    assert second["params_before"] == first["params_after"]
    for trial in accepted_trials:
        assert trial["params_removed"] == trial["params_before"] - trial["params_after"]
    assert second["params_after"] < first["params_after"]


def test_joint_optimizer_resume(tmp_path, monkeypatch):
    ckpt_dir = tmp_path / "checkpoints" / "flap_only_iter_1"
    ckpt_dir.mkdir(parents=True)
    (ckpt_dir / "model.safetensors").touch()

    import json
    cfg_data = {
        "num_hidden_layers": 4,
        "intermediate_size": 56,
        "hidden_size": 32,
    }
    with open(ckpt_dir / "config.json", "w") as f:
        json.dump(cfg_data, f)

    cfg = JointSweepConfig(
        output_dir=str(tmp_path),
        pruning=JointPruningConfig(
            max_iterations=2,
            max_consecutive_block_failures=1,
            initial_flap_ratio=0.05,
            retention=0.95,
            min_remaining_layers=2,
        ),
    )

    # Records must be written under the same benchmark identity the optimizer loads,
    # otherwise the benchmark-scoped resume query cannot see the seeded history.
    seed_benchmark = BenchmarkRegistry.get_benchmark(cfg.evaluation.benchmark)
    tracker = JointExperimentTracker(
        str(tmp_path),
        benchmark_name=seed_benchmark.name,
        metric_name=seed_benchmark.metric_name,
    )
    tracker.log_trial({
        "trial_id": "baseline",
        "iteration": 0,
        "action_type": "baseline",
        "parent_id": "none",
        "params_before": 1000,
        "params_after": 1000,
        "params_removed": 0,
        "param_retention_pct": 100.0,
        "screening_loss": 1.0,
        "accuracy": 0.80,
        "accuracy_retention_pct": 100.0,
        "status": "accepted",
        "checkpoint_path": "unpruned_baseline",
    })
    tracker.log_trial({
        "trial_id": "iter_1_joint_eval_reject",
        "iteration": 1,
        "action_type": "joint",
        "status": "rejected_retention",
        "accuracy": 0.50,
        "accuracy_retention_pct": 62.5,
    })
    tracker.log_trial({
        "trial_id": "iter_1_flap_only",
        "iteration": 1,
        "action_type": "flap_only",
        "parent_id": "baseline",
        "params_before": 1000,
        "params_after": 950,
        "params_removed": 50,
        "param_retention_pct": 95.0,
        "screening_loss": 1.05,
        "accuracy": 0.79,
        "accuracy_retention_pct": 98.75,
        "status": "accepted",
        "checkpoint_path": str(ckpt_dir),
    })

    optimizer = JointIncrementalOptimizer(cfg)
    optimizer.model = DummyModel(num_layers=4, hidden_size=32, intermediate_size=64)
    optimizer.tokenizer = MagicMock()
    optimizer.screening_samples = [MagicMock()]
    optimizer.acceptance_samples = [MagicMock()]
    optimizer.calibration_samples = [MagicMock()]
    optimizer.baseline_accuracy = 0.80
    optimizer.baseline_loss = 1.0
    optimizer.baseline_params = 1000
    optimizer.active_channels = {i: list(range(64)) for i in range(4)}

    optimizer.cached_block_scores = [{"layer_idx": 1, "score": 0.05}]
    optimizer.cached_flap_scores = {i: torch.arange(64, dtype=torch.float32) for i in range(4)}
    optimizer.profiles_valid = True

    monkeypatch.setattr(optimizer, "_refresh_profiles", lambda: None)
    dummy_reloaded_model = DummyModel(num_layers=4, hidden_size=32, intermediate_size=56)

    with patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=dummy_reloaded_model):
        with patch("prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss") as mock_screen:
            mock_screen.return_value = type("ScreenRes", (), {"loss": 1.05})()
            with patch.object(optimizer.benchmark, "evaluate") as mock_eval:
                mock_eval.return_value = type("EvalRes", (), {"accuracy": 0.78, "total_time_sec": 1.0})()
                with patch("prunequest.sweep.optimizer.CheckpointExporter.export_model"):
                    with patch("prunequest.sweep.optimizer.CheckpointValidator.validate", return_value=(True, "OK")):
                        summary = optimizer.optimize(max_iterations=2, resume=True)

    assert summary["status"] == "completed"
    assert optimizer.block_pruning_exhausted is True
    assert any(r["iteration"] == 2 for r in optimizer.tracker.records)


@pytest.mark.parametrize("reject_at", ["screen", "retention"])
def test_rejected_fallback_trial_persists_counts_before_rollback(tmp_path, monkeypatch, reject_at):
    cfg = JointSweepConfig(output_dir=str(tmp_path), pruning=JointPruningConfig(retention=0.95))
    cfg.model.device = "cpu"
    optimizer = JointIncrementalOptimizer(cfg)
    model = DummyModel(num_layers=3, hidden_size=4, intermediate_size=8)
    model.embedding = nn.Embedding(11, 4)
    optimizer.model = model
    optimizer.baseline_accuracy = 0.8
    optimizer.baseline_loss = 1.0
    before = sum(p.numel() for p in model.parameters())
    removed = sum(p.numel() for p in model.model.layers[1].parameters())
    optimizer.baseline_params = before

    candidate = JointCandidate(
        candidate_type="block_only", block_idx=1, plan=None, estimated_params_removed=1,
    )
    monkeypatch.setattr(optimizer, "_propose_candidates", lambda: {"block_only": candidate})
    monkeypatch.setattr(optimizer, "_get_screening_loss_threshold", lambda: 1.5)
    loss = 2.0 if reject_at == "screen" else 1.0
    monkeypatch.setattr("prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss",
                        lambda *args, **kwargs: SimpleNamespace(loss=loss))
    evaluate = MagicMock(return_value=SimpleNamespace(accuracy=0.4, total_time_sec=0.1))
    monkeypatch.setattr(optimizer, "_evaluate_benchmark", evaluate)
    monkeypatch.setattr("prunequest.sweep.optimizer.CheckpointValidator.validate",
                        lambda *args, **kwargs: (True, "OK"))

    result = optimizer.optimize(max_iterations=1, resume=False)

    assert sum(p.numel() for p in model.parameters()) == before
    reloaded = JointExperimentTracker(str(tmp_path))
    trials = [r for r in reloaded.records if r["action_type"] == "block_only"]
    assert len(trials) == 1
    trial = trials[0]
    assert trial["status"] == f"rejected_{reject_at}"
    assert trial["trial_id"] == "iter_1_block_only"
    assert trial["parent_id"] == "baseline"
    assert trial["params_before"] == before
    assert trial["params_after"] == before - removed
    assert trial["params_removed"] == removed
    assert trial["param_retention_pct"] == pytest.approx(100 * (before - removed) / before)
    assert trial["screening_loss"] == loss
    assert trial["rejection_reason"]
    assert not trial["checkpoint_path"]
    assert result["metrics"]["accepted_trials"] == 1
    assert result["best_checkpoint"]["trial_id"] == "baseline"

    with sqlite3.connect(reloaded.db_path) as conn:
        stage = conn.execute("SELECT stage FROM iterations WHERE iteration_id = ?", (trial["trial_id"],)).fetchone()
    if reject_at == "screen":
        evaluate.assert_not_called()
        assert stage == ("screening",)
    else:
        evaluate.assert_called_once()
        assert stage == ("validation",)
        assert trial["accuracy"] == pytest.approx(0.4)
        assert trial["accuracy_retention_pct"] == pytest.approx(50.0)
        assert trial["elapsed_time_sec"] == pytest.approx(0.1)


@pytest.mark.parametrize("status", ["rejected_screen", "rejected_retention", "accepted"])
def test_joint_trial_accounts_for_entire_model_before_rollback(tmp_path, monkeypatch, status):
    cfg = JointSweepConfig(output_dir=str(tmp_path), pruning=JointPruningConfig(retention=0.95))
    cfg.model.device = "cpu"
    optimizer = JointIncrementalOptimizer(cfg)
    model = DummyModel(num_layers=3, hidden_size=4, intermediate_size=8)
    model.embedding = nn.Embedding(11, 4)
    model.model.layers[2].extra = nn.Linear(4, 3, bias=False)
    optimizer.model = model
    optimizer.baseline_accuracy = 0.8
    optimizer.baseline_loss = 1.0
    before = sum(p.numel() for p in model.parameters())
    removed = sum(p.numel() for p in model.model.layers[1].parameters())
    optimizer.baseline_params = before
    candidate = JointCandidate(
        candidate_type="joint", block_idx=1, plan=None, estimated_params_removed=1,
    )
    monkeypatch.setattr(optimizer, "_propose_candidates", lambda: {"joint": candidate})
    monkeypatch.setattr(optimizer, "_get_screening_loss_threshold", lambda: 1.5)
    loss = 2.0 if status == "rejected_screen" else 1.0
    monkeypatch.setattr(
        "prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss",
        lambda *args, **kwargs: SimpleNamespace(loss=loss),
    )
    accuracy = 0.8 if status == "accepted" else 0.4
    monkeypatch.setattr(
        optimizer, "_evaluate_benchmark",
        lambda: SimpleNamespace(accuracy=accuracy, total_time_sec=0.1),
    )
    monkeypatch.setattr("prunequest.sweep.optimizer.CheckpointExporter.export_model", lambda *a, **kw: None)
    monkeypatch.setattr("prunequest.sweep.optimizer.CheckpointValidator.validate", lambda *a, **kw: (True, "OK"))
    optimizer.optimize(max_iterations=1, resume=False)

    [trial] = [r for r in JointExperimentTracker(str(tmp_path)).records if r["action_type"] == "joint"]
    assert trial["status"] == status
    assert trial["params_before"] == before
    assert trial["params_after"] == before - removed
    assert trial["params_removed"] == removed
    actual = before - removed if status == "accepted" else before
    assert sum(p.numel() for p in model.parameters()) == actual


def test_baseline_only_resume_preserves_rejected_layer(tmp_path, monkeypatch):
    cfg = JointSweepConfig(output_dir=str(tmp_path), pruning=JointPruningConfig(retention=0.95))
    cfg.model.device = "cpu"

    def make_optimizer():
        opt = JointIncrementalOptimizer(cfg)
        opt.model = DummyModel(num_layers=3, hidden_size=4, intermediate_size=8)
        opt.baseline_accuracy = 0.8
        opt.baseline_loss = 1.0
        opt.baseline_params = sum(p.numel() for p in opt.model.parameters())
        return opt

    first = make_optimizer()
    candidate = JointCandidate(candidate_type="block_only", block_idx=1, plan=None, estimated_params_removed=1)
    monkeypatch.setattr(first, "_propose_candidates", lambda: {"block_only": candidate})
    monkeypatch.setattr(
        "prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss",
        lambda *a, **kw: SimpleNamespace(loss=10.0),
    )
    first.optimize(max_iterations=1, resume=False)

    resumed = make_optimizer()
    seen = []

    def observe():
        seen.append((resumed.failed_block_indices.copy(), resumed.consecutive_block_failures))
        return {}

    monkeypatch.setattr(resumed, "_propose_candidates", observe)
    resumed.optimize(max_iterations=2, resume=True)
    assert seen == [({1}, 1)]
    assert resumed.tracker.records[-1]["block_idx"] == 1
    assert resumed.tracker.get_latest_accepted() is None


def test_resume_remaps_failed_layer_indices_after_accepted_block(tmp_path):
    cfg = JointSweepConfig(output_dir=str(tmp_path))
    opt = JointIncrementalOptimizer(cfg)
    for trial_id, parent_id, status, idx in [
        ("first_failure", "baseline", "rejected_retention", 3),
        ("accepted", "baseline", "accepted", 1),
        ("last_failure", "accepted", "rejected_screen", 0),
    ]:
        opt.tracker.log_trial({
            "trial_id": trial_id, "parent_id": parent_id, "action_type": "block_only", "status": status,
            "block_idx": idx,
        })
    resumed = JointIncrementalOptimizer(cfg)
    resumed._restore_block_history("accepted")
    assert resumed.failed_block_indices == {0, 2}
    assert resumed.consecutive_block_failures == 1


@pytest.mark.parametrize(("limit", "attempted"), [(1, [0]), (2, [0, 1])])
def test_block_retry_limit_tries_a_different_layer(tmp_path, monkeypatch, limit, attempted):
    cfg = JointSweepConfig(
        output_dir=str(tmp_path),
        pruning=JointPruningConfig(min_remaining_layers=2, max_consecutive_block_failures=limit),
    )
    cfg.model.device = "cpu"
    opt = JointIncrementalOptimizer(cfg)
    opt.model = DummyModel(num_layers=4, hidden_size=4, intermediate_size=8)
    opt.baseline_accuracy = 0.8
    opt.baseline_loss = 1.0
    opt.baseline_params = sum(p.numel() for p in opt.model.parameters())
    opt.cached_block_scores = [{"layer_idx": i, "score": i / 10} for i in range(4)]
    monkeypatch.setattr(opt, "_refresh_profiles", lambda: None)
    monkeypatch.setattr(
        "prunequest.sweep.optimizer.ProxyScreeningEvaluator.evaluate_loss",
        lambda *a, **kw: SimpleNamespace(loss=10.0),
    )
    monkeypatch.setattr("prunequest.sweep.optimizer.CheckpointValidator.validate", lambda *a, **kw: (True, "OK"))

    opt.optimize(max_iterations=3, resume=False)

    trials = [r for r in opt.tracker.records if r["action_type"] == "block_only"]
    assert [r["block_idx"] for r in trials] == attempted
    assert opt.failed_block_indices == set(attempted)
    assert opt.consecutive_block_failures == limit
    assert opt.block_pruning_exhausted
    assert len(opt.model.model.layers) == 4


def test_joint_retry_limit_config_round_trip(tmp_path):
    from pydantic import ValidationError

    assert JointPruningConfig().max_consecutive_block_failures == 2
    with pytest.raises(ValidationError, match="max_consecutive_block_failures"):
        JointPruningConfig(max_consecutive_block_failures=0)

    cfg = JointSweepConfig(pruning=JointPruningConfig(max_consecutive_block_failures=1))
    path = str(tmp_path / "joint.yaml")
    cfg.to_yaml(path)
    assert JointSweepConfig.from_yaml(path).pruning.max_consecutive_block_failures == 1


def test_tracker_recovers_evaluation_counts_without_frontier_pollution(tmp_path):
    tracker = JointExperimentTracker(str(tmp_path))
    for trial_id, action, status, params, accuracy in [
        ("baseline", "baseline", "accepted", 1000, 0.8),
        ("joint", "joint", "accepted", 800, 0.79),
        ("screened", "block_only", "rejected_screen", 600, 0.0),
        ("validated", "block_only", "rejected_retention", 500, 0.7),
    ]:
        tracker.log_trial({
            "trial_id": trial_id, "action_type": action, "status": status,
            "params_after": params, "accuracy": accuracy,
        })
    reloaded = JointExperimentTracker(str(tmp_path))
    metrics = reloaded.get_summary_metrics()
    assert metrics["total_trials"] == 4
    assert metrics["accepted_trials"] == 2
    assert metrics["full_evaluations_executed"] == 3
    assert metrics["evaluations_saved_by_joint"] == 1
    assert metrics["evaluations_saved_by_screening"] == 1
    assert metrics["pareto_points"] == 2
    assert {r["trial_id"] for r in reloaded.pareto_frontier} == {"baseline", "joint"}
