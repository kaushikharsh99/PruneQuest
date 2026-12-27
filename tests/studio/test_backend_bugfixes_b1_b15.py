"""Regression tests for Studio backend bug fixes B1-B6, B8, and B15."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from fastapi.testclient import TestClient
import pytest

from prunequest.orchestrator.hardware import HardwareInspector
from prunequest.orchestrator.presets import OptimizationPreset
from prunequest.orchestrator.strategy import PruningStrategy
from prunequest.runs.manager import RunManager
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager, StudioJob


@pytest.fixture()
def isolated_mgr(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mgr = JobManager()
    runs_root = tmp_path / "runs"
    jobs_dir = runs_root / ".studio-jobs"
    jobs_dir.mkdir(parents=True)
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "_jobs_dir", jobs_dir)
    monkeypatch.setattr(mgr, "_jobs", {})
    monkeypatch.setattr(mgr, "_active_job", None)
    return mgr, runs_root, jobs_dir


def test_b1_delete_run_removes_job_record_so_it_does_not_reappear(isolated_mgr):
    mgr, runs_root, jobs_dir = isolated_mgr
    run_dir = runs_root / "run-ghost"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({"run_id": "run-ghost", "model_id": "Qwen/Qwen2.5-0.5B-Instruct", "status": "completed"}),
        encoding="utf-8",
    )
    job = StudioJob(
        job_id="job_ghost1",
        run_id="run-ghost",
        status="completed",
        request_params={"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "output_dir": str(run_dir)},
    )
    mgr._jobs[job.job_id] = job
    mgr._save_job(job)
    assert (jobs_dir / "job_ghost1.json").exists()

    client = TestClient(create_app())
    res = client.delete("/api/v1/runs/run-ghost")
    assert res.status_code == 200
    assert not run_dir.exists()
    assert job.job_id not in mgr._jobs
    assert not (jobs_dir / "job_ghost1.json").exists()

    listed = client.get("/api/v1/runs").json()
    assert all(r["run_id"] != "run-ghost" for r in listed)


def test_b2_delete_run_rejects_pending_job(isolated_mgr):
    mgr, runs_root, _ = isolated_mgr
    run_dir = runs_root / "run-pending"
    run_dir.mkdir(parents=True)
    job = StudioJob(
        job_id="job_pend1",
        run_id="run-pending",
        status="pending",
        request_params={"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "output_dir": str(run_dir)},
    )
    mgr._jobs[job.job_id] = job

    client = TestClient(create_app())
    res = client.delete("/api/v1/runs/run-pending")
    assert res.status_code == 409
    assert run_dir.exists()
    assert job.job_id in mgr._jobs


def test_b3_b4_preflight_forwards_fields_and_flags_insufficient_disk(isolated_mgr):
    _, runs_root, _ = isolated_mgr
    fake_plan = SimpleNamespace(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        model_type="qwen2",
        strategy=PruningStrategy.BLOCK,
        device="cpu",
        weights_gb=1.0,
        working_memory_gb=1.4,
        free_vram_gb=8.0,
        preset=OptimizationPreset.QUICK,
        retention=0.95,
        max_iterations=2,
        batch_size=1,
        free_disk_gb=0.2,
        disk_needed_gb=2.0,
        disk_sufficient=False,
        warnings=["Model revision warning"],
    )
    client = TestClient(create_app())
    with patch("prunequest.studio.api.routes_optimization.PreflightChecker.plan", return_value=fake_plan) as mock_plan:
        res = client.post(
            "/api/v1/optimization/preflight",
            json={
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "output_dir": str(runs_root / "p1"),
                "split": "test",
                "model_revision": "rev-123",
                "benchmark_constraints": [{"benchmark": "gsm8k", "retention": 0.95}],
            },
        )
    assert res.status_code == 200
    body = res.json()
    assert body["valid"] is False
    assert body["disk_sufficient"] is False
    assert any("Insufficient disk space" in err for err in body["errors"])
    kwargs = mock_plan.call_args.kwargs
    assert kwargs["split"] == "test"
    assert kwargs["model_revision"] == "rev-123"
    assert kwargs["benchmark_constraints"] == [{"benchmark": "gsm8k", "retention": 0.95}]


def test_b3_job_manager_forwards_model_revision_and_split(isolated_mgr):
    mgr, runs_root, _ = isolated_mgr
    job = StudioJob(
        job_id="job_fwd1",
        run_id="run-fwd1",
        status="pending",
        request_params={
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "output_dir": str(runs_root / "fwd"),
            "model_revision": "abc123",
            "split": "dev",
        },
    )
    fake_res = SimpleNamespace(status="completed", to_dict=lambda: {"status": "completed"})
    with patch("prunequest.studio.workers.job_manager.UnifiedOptimizer.optimize", return_value=fake_res) as opt:
        mgr._execute_job(job)
    assert opt.call_args.kwargs["model_revision"] == "abc123"
    assert opt.call_args.kwargs["split"] == "dev"


def test_b6_resolve_checkpoint_blocks_absolute_and_traversal(tmp_path: Path):
    run_dir = tmp_path / "run1"
    inside = run_dir / "best"
    inside.mkdir(parents=True)
    outside = tmp_path / "secret"
    outside.mkdir(parents=True)

    assert RunManager._resolve_checkpoint(str(run_dir), str(outside)) is None
    assert RunManager._resolve_checkpoint(str(run_dir), "../secret") is None
    assert RunManager._resolve_checkpoint(str(run_dir), str(inside)) == str(inside.resolve())
    assert RunManager._resolve_checkpoint(str(run_dir), "best") == str(inside.resolve())


def test_b8_run_summary_includes_baseline_and_zero_baseline_flag(tmp_path: Path):
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "zero-run"
    run_dir.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({
            "run_id": "zero-run",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "results": {
                "original_parameters": 500_000_000,
                "baseline_accuracy": 0.0,
                "accuracy_retention_pct": 100.0,
            },
        }),
        encoding="utf-8",
    )
    summaries = RunManager.list_runs(runs_root=str(runs_root))
    assert len(summaries) == 1
    assert summaries[0].baseline_accuracy == 0.0
    assert summaries[0].zero_baseline is True


def test_b15_hardware_inspector_detects_mps_and_exposes_devices(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr("prunequest.orchestrator.hardware.torch.cuda.is_available", lambda: False)
    fake_mps = SimpleNamespace(is_available=lambda: True)
    monkeypatch.setattr("prunequest.orchestrator.hardware.torch.backends.mps", fake_mps, raising=False)
    report = HardwareInspector.inspect(target_dir=str(tmp_path))
    assert report.backend == "mps"
    assert report.mps_available is True
    assert report.is_cpu_only is False
    ids = [d["id"] for d in report.available_devices]
    assert "mps" in ids and "cpu" in ids
    all_devs = HardwareInspector.list_available_devices(system_ram_gb=16.0, available_ram_gb=12.0)
    assert [d["id"] for d in all_devs] == ["mps", "cpu"]
