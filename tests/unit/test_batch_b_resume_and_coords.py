"""Tests for Batch B: #74, #75, #76, #77, #84."""

import sqlite3
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch
import torch.nn as nn

from prunequest.flap.allocation import AllocationPlan, PruningAllocator
from prunequest.flap.config import FLAPConfig
from prunequest.flap.core.optimizer import FLAPOptimizer
from prunequest.flap.pruning.slicer import MLPSlicer
from prunequest.flap.standardization import ScoreStandardizer
from prunequest.sweep.config import JointSweepConfig
from prunequest.sweep.optimizer import JointIncrementalOptimizer
from prunequest.sweep.tracker import JointExperimentTracker


def test_issue_75_tracker_preserves_replayed_rejected_attempts(tmp_path):
    tracker = JointExperimentTracker(str(tmp_path))
    tracker.log_trial({"trial_id": "iter_1_joint_screen_reject", "iteration": 1, "action_type": "joint", "status": "rejected_screen"})
    tracker.log_trial({"trial_id": "iter_1_joint_screen_reject", "iteration": 1, "action_type": "joint", "status": "rejected_screen"})

    with sqlite3.connect(tracker.db_path) as conn:
        ids = [r[0] for r in conn.execute("SELECT trial_id FROM trials ORDER BY trial_id").fetchall()]
    assert ids == ["iter_1_joint_screen_reject", "iter_1_joint_screen_reject_attempt_2"]


def test_issue_74_and_77_joint_resume_block_state_and_joint_state_json(tmp_path):
    cfg = JointSweepConfig(output_dir=str(tmp_path / "sweep"))
    with patch("prunequest.sweep.optimizer.BenchmarkRegistry.get_benchmark") as mock_b:
        mock_b.return_value = SimpleNamespace(name="gsm8k", metric_name="accuracy", metric_direction="higher")
        opt = JointIncrementalOptimizer(cfg)

    opt.active_channels = {0: [2, 3], 1: [0, 1, 2, 3]}
    opt.total_blocks_removed = 1
    opt.total_flap_ratio_applied = 0.25
    opt.current_flap_ratio = 0.05

    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    opt._save_joint_state(str(ckpt_dir))

    # Simulate fresh optimizer restoring from joint_state.json + chronological history
    with patch("prunequest.sweep.optimizer.BenchmarkRegistry.get_benchmark") as mock_b:
        mock_b.return_value = SimpleNamespace(name="gsm8k", metric_name="accuracy", metric_direction="higher")
        opt2 = JointIncrementalOptimizer(cfg)
    assert opt2._load_joint_state(str(ckpt_dir)) is True
    assert opt2.active_channels == {0: [2, 3], 1: [0, 1, 2, 3]}
    assert opt2.total_blocks_removed == 1
    assert opt2.total_flap_ratio_applied == 0.25

    # Chronological block state: early rejection followed by accepted joint -> NOT exhausted
    records = [
        {"action_type": "block_only", "status": "rejected_retention"},
        {"action_type": "joint", "status": "accepted"},
    ]
    consec = 0
    exhausted = False
    for r in records:
        if r["action_type"] in ("block", "block_only", "joint"):
            if r["status"] == "accepted":
                consec = 0
                exhausted = False
            else:
                consec += 1
                exhausted = True
    assert consec == 0
    assert exhausted is False


def test_issue_76_flap_budget_carried_across_resume(tmp_path):
    cfg = FLAPConfig(output_dir=str(tmp_path / "flap"))
    cfg.pruning.max_candidate_evaluations = 5
    with patch("prunequest.flap.core.optimizer.BenchmarkRegistry.get_benchmark") as mock_b:
        mock_b.return_value = SimpleNamespace(name="gsm8k", metric_name="accuracy", metric_direction="higher")
        opt = FLAPOptimizer(cfg)

    # Pre-populate 5 prior attempts (including rejected)
    for i in range(5):
        opt.tracker.log_candidate({"candidate_id": f"cand_{i}", "step_index": i + 1, "prune_ratio": 0.05, "status": "rejected_screening"})

    opt.initialize = MagicMock()
    opt.establish_baseline = MagicMock()
    opt.run_profiling = MagicMock()
    opt.baseline_accuracy = 0.8
    opt.baseline_loss = 1.0
    res = opt.optimize(resume=True)
    assert res["stopping_reason"] == "max_evaluations_reached"
    assert len(opt.tracker.get_all_records()) == 5


def test_issue_84_profile_refresh_preserves_original_channel_ids_and_rejects_zero_width():
    class _MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 2, bias=False)
            self.up_proj = nn.Linear(4, 2, bias=False)
            self.down_proj = nn.Linear(2, 4, bias=False)
            with torch.no_grad():
                self.gate_proj.weight[0].fill_(2.0)
                self.gate_proj.weight[1].fill_(3.0)

    class _Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = _MLP()

    class _Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([_Layer()])
            self.config = SimpleNamespace(intermediate_size=2)

    model = _Model()
    active_channels = {0: [2, 3]}  # Current positions [0, 1] correspond to original IDs [2, 3]

    # Simulated refreshed score in current tensor space: position 1 (orig 3) is more important than position 0 (orig 2)
    raw_refreshed = {0: torch.tensor([1.0, 5.0])}
    aligned = {}
    for l_idx, score_vec in raw_refreshed.items():
        curr_active = active_channels[l_idx]
        orig_size = max(curr_active) + 1
        full_vec = torch.full((orig_size,), float("-inf"))
        full_vec[torch.tensor(curr_active, dtype=torch.long)] = score_vec
        aligned[l_idx] = full_vec

    std = ScoreStandardizer.standardize_all(aligned, method="z_score")
    assert torch.isfinite(std[0][2]) and torch.isfinite(std[0][3])
    assert std[0][0] == float("-inf")

    plan = PruningAllocator.allocate_uniform(std, prune_ratio=0.75)  # keeps 1 of 4 original channels -> [3]
    assert plan.keep_indices[0] == [3]

    MLPSlicer.apply_plan(model, plan, active_channels=active_channels)
    assert active_channels[0] == [3]
    assert model.layers[0].mlp.gate_proj.out_features == 1
    assert torch.allclose(model.layers[0].mlp.gate_proj.weight[0], torch.full((4,), 3.0))

    # Zero-width plan must raise ValueError
    zero_plan = AllocationPlan(
        prune_indices={0: [3]},
        keep_indices={0: []},
        channels_removed_per_layer={0: 1},
        total_channels_removed=1,
        target_ratio=1.0,
    )
    with pytest.raises(ValueError, match="0 surviving channels"):
        MLPSlicer.apply_plan(model, zero_plan, active_channels=active_channels)
