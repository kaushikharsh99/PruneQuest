"""Tests for Issue #110: consolidated registries, trackers, exporters, validators, and BiasCompensator."""

import sqlite3
from types import SimpleNamespace

import torch
import torch.nn as nn

from prunequest.export.checkpoint import CheckpointExporter
from prunequest.export.validation import CheckpointValidator, SubprocessValidator
from prunequest.flap.allocation import AllocationPlan
from prunequest.flap.pruning.manager import PruningStateManager
from prunequest.flap.pruning.slicer import MLPSlicer
from prunequest.models.registry import ModelRegistry
from prunequest.reporting.unified import UnifiedReportGenerator
from prunequest.sweep.tracker import JointExperimentTracker


def _make_dummy_mlp_model():
    class DummyMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(4, 4, bias=False)
            self.up_proj = nn.Linear(4, 4, bias=False)
            self.down_proj = nn.Linear(4, 4, bias=False)
            with torch.no_grad():
                self.down_proj.weight.fill_(1.0)

    class DummyLayer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = DummyMLP()

    class DummyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([DummyLayer()])
            self.config = SimpleNamespace(intermediate_size=4, mlp_bias=False)

    return DummyModel()


def test_bias_compensator_wired_and_restorable():
    model = _make_dummy_mlp_model()
    backup = PruningStateManager.backup_mlp_weights(model)
    plan = AllocationPlan(
        prune_indices={0: [2, 3]},
        keep_indices={0: [0, 1]},
        channels_removed_per_layer={0: 2},
        total_channels_removed=2,
        target_ratio=0.5,
    )
    means = {0: torch.tensor([1.0, 2.0, 3.0, 4.0])}

    MLPSlicer.apply_plan(model, plan, means=means, apply_bias_compensation=True)

    assert model.layers[0].mlp.down_proj.bias is not None
    assert torch.allclose(model.layers[0].mlp.down_proj.bias.data, torch.full((4,), 7.0))
    assert model.config.mlp_bias is True

    PruningStateManager.restore_mlp_weights(model, backup)
    assert model.layers[0].mlp.down_proj.bias is None
    assert model.config.mlp_bias is False


def test_joint_tracker_mirrors_to_canonical_iterations_table(tmp_path):
    tracker = JointExperimentTracker(str(tmp_path))
    tracker.log_trial({
        "trial_id": "baseline",
        "iteration": 0,
        "action_type": "baseline",
        "params_before": 1000,
        "params_after": 1000,
        "params_removed": 0,
        "param_retention_pct": 100.0,
        "accuracy": 0.8,
        "accuracy_retention_pct": 100.0,
        "status": "accepted",
        "checkpoint_path": "unpruned_baseline",
    })

    with sqlite3.connect(tracker.db_path) as conn:
        rows = conn.execute("SELECT iteration_id, pruning_type, accuracy FROM iterations").fetchall()
    assert rows == [("baseline", "baseline", 0.8)]

    details = SimpleNamespace(run_dir=str(tmp_path))
    extracted = UnifiedReportGenerator._extract_candidate_records(details)
    assert len(extracted) == 1
    assert extracted[0]["iteration_id"] == "baseline"


def test_unified_registry_exporter_and_validator_aliases():
    from prunequest.flap.models.registry import ModelRegistry as FlapRegistry
    from prunequest.flap.export.validator import CheckpointValidator as FlapValidator

    assert FlapRegistry is ModelRegistry
    assert FlapValidator is CheckpointValidator
    assert hasattr(CheckpointExporter, "export_model")
    assert hasattr(SubprocessValidator, "validate_checkpoint")
