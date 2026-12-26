"""Tests for the non-zero baseline_accuracy guard in UnifiedOptimizer and CLI."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from typer.testing import CliRunner

from prunequest.cli import app
from prunequest.exceptions import BenchmarkError
from prunequest.orchestrator.optimizer import UnifiedOptimizer
from prunequest.orchestrator.strategy import PruningStrategy


def _make_plan(tmp_path: Path):
    return SimpleNamespace(
        model_id="synthetic/model",
        model_type="qwen2",
        strategy=PruningStrategy.BLOCK,
        benchmark="gsm8k",
        retain=0.95,
        preset=SimpleNamespace(name="quick", calibration_samples=8, screening_samples=4, acceptance_samples=8),
        device="cpu",
        weights_gb=0.5,
        working_memory_gb=1.0,
        free_vram_gb=8.0,
        free_disk_gb=100.0,
        disk_needed_gb=2.0,
        disk_sufficient=True,
        parameter_count=1_000_000,
        batch_size=1,
        max_iterations=1,
        warnings=[],
        dataset_format=None,
    )


def test_zero_baseline_blocks_pruning_by_default_and_allows_override(tmp_path: Path):
    plan = _make_plan(tmp_path)
    blocked_dir = tmp_path / "blocked"
    allowed_dir = tmp_path / "allowed"
    mock_cfg = MagicMock()
    mock_cfg.to_yaml = MagicMock()
    controller = MagicMock()
    controller.baseline_accuracy = 0.0
    controller.baseline_params = 1_000_000
    controller.tracker.get_baseline.return_value = None
    controller.run_baseline.return_value = {"accuracy": 0.0, "params_after": 1_000_000}
    controller.run.return_value = {
        "status": "completed",
        "best_checkpoint": None,
        "original_params": 1_000_000,
        "final_params": 1_000_000,
        "baseline_accuracy": 0.0,
        "final_accuracy": 0.0,
    }

    with (
        patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=plan),
        patch(
            "prunequest.orchestrator.optimizer.AutoConfigBuilder.build",
            return_value=(mock_cfg, PruningStrategy.BLOCK, plan.preset, "cpu", str(blocked_dir)),
        ),
        patch("prunequest.core.controller.SearchController", return_value=controller),
    ):
        with pytest.raises(BenchmarkError, match="0.0%"):
            UnifiedOptimizer.optimize(
                model="synthetic/model",
                benchmark="gsm8k",
                strategy="block",
                output=str(blocked_dir),
                no_progress=True,
                resume=False,
            )
        controller.run.assert_not_called()

    with (
        patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=plan),
        patch(
            "prunequest.orchestrator.optimizer.AutoConfigBuilder.build",
            return_value=(mock_cfg, PruningStrategy.BLOCK, plan.preset, "cpu", str(allowed_dir)),
        ),
        patch("prunequest.core.controller.SearchController", return_value=controller),
    ):
        res_allowed = UnifiedOptimizer.optimize(
            model="synthetic/model",
            benchmark="gsm8k",
            strategy="block",
            output=str(allowed_dir),
            no_progress=True,
            resume=False,
            allow_zero_baseline=True,
        )
        assert res_allowed.status == "completed"
        assert res_allowed.baseline_accuracy == 0.0
        assert res_allowed.accuracy_retention == 0.0
        controller.run.assert_called_once()


def test_guard_zero_baseline_helper_raises_on_zero_and_nan():
    with pytest.raises(BenchmarkError, match="0.0%"):
        UnifiedOptimizer._guard_zero_baseline(0.0, "gsm8k", allow_zero_baseline=False)
    with pytest.raises(BenchmarkError, match="0.0%"):
        UnifiedOptimizer._guard_zero_baseline(float("nan"), "gsm8k", allow_zero_baseline=False)
    UnifiedOptimizer._guard_zero_baseline(0.0, "gsm8k", allow_zero_baseline=True)
    UnifiedOptimizer._guard_zero_baseline(0.42, "gsm8k", allow_zero_baseline=False)


def test_cli_optimize_forwards_allow_zero_baseline():
    runner = CliRunner()
    with patch("prunequest.cli.UnifiedOptimizer.optimize") as mock_opt:
        mock_opt.return_value = SimpleNamespace(status="completed")
        result = runner.invoke(
            app,
            ["optimize", "synthetic/model", "--benchmark", "gsm8k", "--allow-zero-baseline", "--no-progress"],
        )
    assert result.exit_code == 0, result.output
    assert mock_opt.call_args.kwargs["allow_zero_baseline"] is True
