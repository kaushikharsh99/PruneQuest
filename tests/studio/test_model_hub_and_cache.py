"""Offline tests for HF Model Hub search, local cache usage browser, and safe
disk cleanup endpoints (#237)."""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from prunequest.studio.api import routes_models
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager


@pytest.fixture()
def hub_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cache_dir = tmp_path / "hf_cache"
    runs_root = tmp_path / "runs"
    cache_dir.mkdir()
    runs_root.mkdir()
    monkeypatch.setenv("HF_HUB_CACHE", str(cache_dir))

    mgr = JobManager()
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    return TestClient(create_app()), cache_dir, runs_root, mgr


def test_hub_search_tags_compatibility_filters_and_handles_offline(hub_client, monkeypatch: pytest.MonkeyPatch):
    client, _, _, _ = hub_client
    fake_payload = [
        {"id": "Qwen/Qwen2.5-0.5B-Instruct", "downloads": 500_000, "likes": 400, "tags": ["qwen2"]},
        {"id": "meta-llama/Llama-3.2-1B-Instruct", "downloads": 800_000, "likes": 900, "tags": ["llama"]},
        {"id": "custom-org/exotic-ssm-1b", "downloads": 1_000, "likes": 5, "tags": ["mamba"]},
    ]
    monkeypatch.setattr(routes_models, "_fetch_hf_hub_models", lambda _q, _lim: fake_payload)

    all_res = client.get("/api/v1/models/hub-search?q=instruct")
    assert all_res.status_code == 200
    items = all_res.json()["results"]
    assert all_res.json()["online"] is True
    by_id = {m["model_id"]: m for m in items}
    assert by_id["Qwen/Qwen2.5-0.5B-Instruct"]["compatible"] is True
    assert by_id["Qwen/Qwen2.5-0.5B-Instruct"]["family"] == "Qwen2"
    assert by_id["custom-org/exotic-ssm-1b"]["compatible"] is False

    filtered = client.get("/api/v1/models/hub-search?q=instruct&family=llama")
    assert filtered.status_code == 200
    assert [m["model_id"] for m in filtered.json()["results"]] == ["meta-llama/Llama-3.2-1B-Instruct"]

    def offline(_q, _lim):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(routes_models, "_fetch_hf_hub_models", offline)
    off_res = client.get("/api/v1/models/hub-search?q=qwen")
    assert off_res.status_code == 200
    assert off_res.json()["online"] is False
    assert off_res.json()["results"] == []


def test_cache_browser_and_safe_delete_guards(hub_client, monkeypatch: pytest.MonkeyPatch):
    client, cache_dir, runs_root, mgr = hub_client

    # Populate cached HF repo
    cached_repo = cache_dir / "models--Qwen--Qwen2.5-0.5B-Instruct"
    snap = cached_repo / "snapshots" / "rev1"
    snap.mkdir(parents=True)
    (snap / "model.safetensors").write_bytes(b"x" * 2048)

    # Populate run with best checkpoint + intermediate checkpoint
    run_dir = runs_root / "run-disk-1"
    best_dir = run_dir / "iter_best"
    inter_dir = run_dir / "iter_001"
    best_dir.mkdir(parents=True)
    inter_dir.mkdir(parents=True)
    (best_dir / "weights.bin").write_bytes(b"b" * 1024)
    (inter_dir / "weights.bin").write_bytes(b"i" * 4096)
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": "run-disk-1",
                "checkpoint_directory": str(best_dir),
                "results": {"best_checkpoint": str(best_dir)},
            }
        ),
        encoding="utf-8",
    )

    listing = client.get("/api/v1/models/cache")
    assert listing.status_code == 200
    body = listing.json()
    assert len(body["hf_models"]) == 1
    assert body["hf_models"][0]["repo_id"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert body["hf_models"][0]["size_bytes"] == 2048
    # Best checkpoint must NOT appear as removable intermediate
    assert [i["name"] for i in body["runs_intermediates"]] == ["iter_001"]
    assert body["runs_intermediate_total_bytes"] == 4096

    # Reject delete without confirm=true
    assert client.post(
        "/api/v1/models/cache/delete",
        json={"kind": "hf_cache", "id": cached_repo.name, "confirm": False},
    ).status_code == 400

    # Reject deleting best checkpoint even if named iter_*
    assert client.post(
        "/api/v1/models/cache/delete",
        json={"kind": "run_intermediate", "run_id": "run-disk-1", "id": "iter_best", "confirm": True},
    ).status_code == 400

    # Reject deleting intermediate checkpoint from active run
    monkeypatch.setattr(mgr, "get_active_job", lambda: SimpleNamespace(run_id="run-disk-1", status="running"))
    assert client.post(
        "/api/v1/models/cache/delete",
        json={"kind": "run_intermediate", "run_id": "run-disk-1", "id": "iter_001", "confirm": True},
    ).status_code == 409

    # Valid delete removes intermediate and HF cache cleanly
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    del_inter = client.post(
        "/api/v1/models/cache/delete",
        json={"kind": "run_intermediate", "run_id": "run-disk-1", "id": "iter_001", "confirm": True},
    )
    assert del_inter.status_code == 200
    assert del_inter.json()["freed_bytes"] == 4096
    assert not inter_dir.exists()
    assert best_dir.exists()

    del_hf = client.post(
        "/api/v1/models/cache/delete",
        json={"kind": "hf_cache", "id": cached_repo.name, "confirm": True},
    )
    assert del_hf.status_code == 200
    assert del_hf.json()["freed_bytes"] == 2048
    assert not cached_repo.exists()
