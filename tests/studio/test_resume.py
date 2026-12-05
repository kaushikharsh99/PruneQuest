"""Regression tests for Studio's resume request and worker handoff."""

import json
from threading import Event
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient
import pytest

from prunequest.orchestrator.optimizer import OptimizationResult, UnifiedOptimizer
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager
from prunequest.sweep.config import JointSweepConfig


@pytest.fixture
def manager(monkeypatch, tmp_path):
    monkeypatch.setattr(JobManager, "_instance", None)
    return JobManager(runs_root=str(tmp_path / "runs"))


@pytest.fixture
def optimizer(monkeypatch):
    def complete(**kwargs):
        return OptimizationResult(
            status="completed",
            run_id=kwargs["resume_run_id"],
            best_checkpoint=None,
            original_params=10,
            final_params=8,
            params_pruned=2,
            compression_ratio=1.25,
            baseline_accuracy=0.8,
            final_accuracy=0.8,
            accuracy_retention=1.0,
            strategy_used="joint",
            iterations_completed=3,
            run_dir=kwargs["output"],
        )

    optimize = Mock(side_effect=complete)
    monkeypatch.setattr(UnifiedOptimizer, "optimize", optimize)
    finished = Event()
    execute_job = JobManager._execute_job

    def execute_and_signal(manager, job):
        try:
            execute_job(manager, job)
        finally:
            finished.set()

    monkeypatch.setattr(JobManager, "_execute_job", execute_and_signal)
    return optimize, finished


def test_resume_uses_manifest_id_and_original_settings(tmp_path, manager, optimizer):
    run_dir = tmp_path / "runs" / "directory-name"
    run_dir.mkdir(parents=True)
    run_id = "original-public-id"
    config = JointSweepConfig()
    config.model.model_id = "org/original-model"
    config.model.device = "cpu"
    config.pruning.retention = 0.973456
    config.evaluation.batch_size = 3
    config.output_dir = str(run_dir)
    config_path = run_dir / "resolved_config.yaml"
    config.to_yaml(str(config_path))
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_id": run_id,
        "status": "interrupted",
        "resumable": True,
        "model_id": config.model.model_id,
        "strategy": "joint",
        "benchmark": "gsm8k",
        "preset": "thorough",
        "device": "cpu",
        "retention_target": config.pruning.retention,
        "results": {"retention_target_pct": 97.35},
    }), encoding="utf-8")

    with TestClient(create_app()) as client:
        response = client.post(f"/api/v1/runs/{run_dir.name}/resume")
        assert response.status_code == 200, response.text
        assert response.json()["run_id"] == run_id
        optimize, finished = optimizer
        assert finished.wait(5)
        optimize.assert_called_once()
        kwargs = optimize.call_args.kwargs
        assert kwargs["resume_run_id"] == run_id
        assert kwargs["resume"] is True
        assert kwargs["output"] == str(run_dir)
        assert kwargs["config"] == str(config_path)
        assert kwargs["model"] == config.model.model_id
        assert kwargs["retain"] == config.pruning.retention
        assert kwargs["strategy"] == "joint"
        assert kwargs["device"] == "cpu"
        assert manager.get_job(response.json()["job_id"]).status == "completed"
        assert client.get(f"/api/v1/runs/{run_id}").json()["run_id"] == run_id


def test_resume_recovered_studio_job_without_manifest(monkeypatch, manager, optimizer):
    options = {
        "model_id": "org/original-model",
        "benchmark": "gsm8k",
        "strategy": "joint",
        "preset": "quick",
        "retain": 0.974321,
        "device": "cpu",
        "batch_size": 3,
        "max_iterations": 8,
        "dataset": "org/my-dataset",
        "input_column": "prompt",
        "target_column": "answer",
        "metric": "exact_match",
        "calibration_dataset": "org/my-calibration-dataset",
    }
    with patch("prunequest.studio.workers.job_manager.threading.Thread"):
        original = manager.start_job(options)
    monkeypatch.setattr(JobManager, "_instance", None)
    restarted = JobManager(runs_root=manager.runs_root)
    assert restarted.get_job(original.job_id).status == "interrupted"

    optimize, finished = optimizer

    with TestClient(create_app()) as client:
        assert client.get(f"/api/v1/runs/{original.run_id}").json()["resumable"] is True
        assert client.get("/api/v1/runs").json()[0]["resumable"] is True
        response = client.post(f"/api/v1/runs/{original.job_id}/resume")
        assert response.status_code == 200, response.text
        assert response.json()["run_id"] == original.run_id
        assert response.json()["job_id"] != original.job_id
        assert finished.wait(5)
        optimize.assert_called_once()
        kwargs = optimize.call_args.kwargs
        assert kwargs["resume_run_id"] == original.run_id
        assert kwargs["resume"] is True
        assert kwargs["config"] is None
        assert kwargs["output"] == original.request_params["output_dir"]
        assert kwargs["model"] == options["model_id"]
        for name in options.keys() - {"model_id"}:
            assert kwargs[name] == options[name]


def test_resume_legacy_results_without_manifest(tmp_path, manager, optimizer):
    run_dir = tmp_path / "runs" / "legacy-run"
    run_dir.mkdir(parents=True)
    config = JointSweepConfig()
    config.model.model_id = "org/legacy-model"
    config.pruning.retention = 0.987654
    config_path = run_dir / "resolved_config.yaml"
    config.to_yaml(str(config_path))
    (run_dir / "results.json").write_text(json.dumps({
        "run_id": "legacy-public-id",
        "status": "interrupted",
        "model_id": config.model.model_id,
        "strategy": "joint",
        "benchmark": "gsm8k",
        "retention_target_pct": 98.77,
    }), encoding="utf-8")

    with TestClient(create_app()) as client:
        response = client.post("/api/v1/runs/legacy-public-id/resume")
        assert response.status_code == 200, response.text
        assert response.json()["run_id"] == "legacy-public-id"
        optimize, finished = optimizer
        assert finished.wait(5)
        optimize.assert_called_once()
        kwargs = optimize.call_args.kwargs
        assert kwargs["resume_run_id"] == "legacy-public-id"
        assert kwargs["resume"] is True
        assert kwargs["config"] == str(config_path)


def test_resume_rejects_completed_run(tmp_path, manager, optimizer):
    run_dir = tmp_path / "runs" / "completed-run"
    run_dir.mkdir(parents=True)
    JointSweepConfig().to_yaml(str(run_dir / "resolved_config.yaml"))
    (run_dir / "manifest.json").write_text(json.dumps({
        "run_id": run_dir.name,
        "status": "completed",
        "model_id": "org/original-model",
        "strategy": "joint",
    }), encoding="utf-8")

    with TestClient(create_app()) as client:
        response = client.post(f"/api/v1/runs/{run_dir.name}/resume")
        assert response.status_code == 409, response.text
        optimizer[0].assert_not_called()
        assert not manager.list_jobs()
