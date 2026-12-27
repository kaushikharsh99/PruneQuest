"""Offline tests for run artifact downloads, checkpoint archives, metadata editing,
server-side pagination, bulk delete preview, and clone-config (#238)."""

from __future__ import annotations

import json
import tarfile
import zipfile
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager


def _create_run(runs_root: Path, run_id: str, model_id: str = "Qwen/Qwen2.5-0.5B-Instruct", status: str = "completed") -> Path:
    run_dir = runs_root / run_id
    ckpt_dir = run_dir / "best_checkpoint"
    reports_dir = run_dir / "reports"
    ckpt_dir.mkdir(parents=True)
    reports_dir.mkdir(parents=True)
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    (ckpt_dir / "model.safetensors").write_bytes(b"weights-data" * 16)
    (run_dir / "resolved_config.yaml").write_text(
        f"model:\n  model_id: {model_id}\noptimization:\n  strategy: flap\n  preset: quick\n  retention_target: 0.96\n",
        encoding="utf-8",
    )
    (run_dir / "history.csv").write_text("iter,acc\n0,0.5\n", encoding="utf-8")
    (reports_dir / "summary.md").write_text("# Summary\n", encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model_id": model_id,
                "strategy": "flap",
                "benchmark": "gsm8k",
                "preset": "quick",
                "device": "cpu",
                "status": status,
                "retention_target": 0.96,
                "checkpoint_directory": str(ckpt_dir),
                "results": {
                    "best_checkpoint": str(ckpt_dir),
                    "original_parameters": 500_000_000,
                    "final_parameters": 420_000_000,
                    "parameters_pruned": 80_000_000,
                    "baseline_accuracy": 0.5,
                    "final_accuracy": 0.48,
                    "accuracy_retention_pct": 96.0,
                },
                "created_at": f"2026-12-27T0{len(run_id) % 9}:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    return run_dir


@pytest.fixture()
def runs_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    _create_run(runs_root, "run-a", "Qwen/Qwen2.5-0.5B-Instruct")
    _create_run(runs_root, "run-bb", "meta-llama/Llama-3.2-1B-Instruct")
    _create_run(runs_root, "run-ccc", "mistralai/Mistral-7B-v0.1")

    mgr = JobManager()
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    monkeypatch.setattr(mgr, "list_jobs", lambda: [])
    monkeypatch.setattr(mgr, "get_job", lambda _rid: None)
    monkeypatch.setattr(mgr, "remove_job", lambda *args, **kwargs: None)
    return TestClient(create_app()), runs_root, mgr


def test_metadata_update_pagination_and_search(runs_client):
    client, runs_root, _ = runs_client

    patch = client.patch(
        "/api/v1/runs/run-a/metadata",
        json={"display_name": "Qwen baseline sweep", "notes": "Best latency", "tags": ["prod", "fast"], "pinned": True},
    )
    assert patch.status_code == 200
    assert patch.json()["pinned"] is True
    assert patch.json()["tags"] == ["prod", "fast"]
    # Original manifest remains untouched
    assert "display_name" not in (runs_root / "run-a" / "manifest.json").read_text(encoding="utf-8")

    # List endpoint preserves array default + X-Total-Count header
    page1 = client.get("/api/v1/runs?limit=2&offset=0")
    assert page1.status_code == 200
    assert page1.headers["X-Total-Count"] == "3"
    assert len(page1.json()) == 2

    # include_total envelope + search/tag/pinned filters
    env = client.get("/api/v1/runs?include_total=true&q=latency&tag=prod&pinned_only=true")
    assert env.status_code == 200
    body = env.json()
    assert body["total"] == 1
    assert body["items"][0]["run_id"] == "run-a"
    assert body["items"][0]["display_name"] == "Qwen baseline sweep"


def test_artifact_downloads_checkpoint_archives_and_clone_config(runs_client):
    client, _, _ = runs_client

    # Allowlisted artifact download
    cfg = client.get("/api/v1/runs/run-a/artifacts/download?name=resolved_config.yaml")
    assert cfg.status_code == 200
    assert "attachment;" in cfg.headers["content-disposition"]
    assert "Qwen/Qwen2.5-0.5B-Instruct" in cfg.text

    assert client.get("/api/v1/runs/run-a/artifacts/download?name=manifest.json").status_code == 400

    # Zip archive
    zres = client.get("/api/v1/runs/run-a/checkpoint/archive?format=zip")
    assert zres.status_code == 200
    with zipfile.ZipFile(BytesIO(zres.content)) as zf:
        assert "config.json" in zf.namelist()
        assert "model.safetensors" in zf.namelist()

    # Tar.gz archive
    tres = client.get("/api/v1/runs/run-a/checkpoint/archive?format=tar.gz")
    assert tres.status_code == 200
    with tarfile.open(fileobj=BytesIO(tres.content), mode="r:gz") as tf:
        assert "config.json" in tf.getnames()

    # Clone config
    clone = client.get("/api/v1/runs/run-a/clone-config")
    assert clone.status_code == 200
    c = clone.json()["config"]
    assert c["model_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert c["strategy"] == "flap"
    assert c["preset"] == "quick"
    assert c["retain"] == pytest.approx(0.96)


def test_bulk_delete_dry_run_and_active_skip(runs_client, monkeypatch: pytest.MonkeyPatch):
    client, runs_root, mgr = runs_client
    active_job = SimpleNamespace(
        job_id="run-bb",
        run_id="run-bb",
        status="running",
        request_params={"output_dir": str(runs_root / "run-bb")},
    )
    monkeypatch.setattr(mgr, "get_job", lambda rid: active_job if rid == "run-bb" else None)

    preview = client.post(
        "/api/v1/runs/bulk-delete",
        json={"run_ids": ["run-a", "run-bb", "missing-run"], "dry_run": True},
    )
    assert preview.status_code == 200
    p = preview.json()
    assert p["deleted_count"] == 0
    assert [d["run_id"] for d in p["deletable"]] == ["run-a"]
    assert p["reclaim_bytes"] > 0
    assert len(p["skipped"]) == 2
    assert (runs_root / "run-a").exists()

    execute = client.post(
        "/api/v1/runs/bulk-delete",
        json={"run_ids": ["run-a", "run-bb"], "dry_run": False},
    )
    assert execute.status_code == 200
    assert execute.json()["deleted_count"] == 1
    assert not (runs_root / "run-a").exists()
    assert (runs_root / "run-bb").exists()
