"""Offline unit and API tests for OpenAI-compatible serving endpoints (/v1/models,
/v1/chat/completions) and SHA-256 hashed local API keys (#235)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from prunequest.studio.api import routes_chat
from prunequest.studio.security.api_keys import API_KEY_PREFIX, ApiKeyStore
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager
from prunequest.studio.workers.model_session import ModelSessionManager


def _make_completed_run(runs_root: Path, run_id: str = "run-serve-1") -> Path:
    run_dir = runs_root / run_id
    ckpt_dir = run_dir / "best_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    (run_dir / "manifest.json").write_text(
        json.dumps(
            {
                "run_id": run_id,
                "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
                "strategy": "flap",
                "benchmark": "gsm8k",
                "status": "completed",
                "checkpoint_directory": str(ckpt_dir),
                "results": {
                    "best_checkpoint": str(ckpt_dir),
                    "original_parameters": 500_000_000,
                    "final_parameters": 400_000_000,
                    "parameters_pruned": 100_000_000,
                    "baseline_accuracy": 0.5,
                    "final_accuracy": 0.49,
                    "accuracy_retention_pct": 98.0,
                },
                "created_at": "2026-12-27T07:00:00Z",
            }
        ),
        encoding="utf-8",
    )
    return ckpt_dir


@pytest.fixture()
def openai_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    _make_completed_run(runs_root, "run-serve-1")

    # Incomplete run must not appear in /v1/models
    inc_dir = runs_root / "run-failed-1"
    inc_dir.mkdir()
    (inc_dir / "manifest.json").write_text(
        json.dumps({"run_id": "run-failed-1", "status": "failed", "results": {}}),
        encoding="utf-8",
    )

    mgr = JobManager()
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    monkeypatch.setattr(mgr, "list_jobs", lambda: [])
    monkeypatch.setattr(mgr, "get_job", lambda _rid: None)

    session_mgr = ModelSessionManager()
    session_mgr.reset()
    yield TestClient(create_app()), runs_root, mgr, session_mgr
    session_mgr.reset()


def test_api_key_store_hashes_tokens_and_supports_rotate_revoke(tmp_path: Path):
    store = ApiKeyStore(tmp_path / "keys.json")
    meta, raw = store.create_key("IDE Client")
    assert raw.startswith(API_KEY_PREFIX)
    assert meta["active"] is True
    assert raw not in (tmp_path / "keys.json").read_text(encoding="utf-8")

    # List never reveals token hash or raw token
    listed = store.list_keys()
    assert len(listed) == 1
    assert "token_hash" not in listed[0]

    assert store.verify_bearer(f"Bearer {raw}") is not None
    assert store.verify_bearer(f"Bearer {raw}x") is None
    assert store.verify_bearer("Basic abc") is None

    rotated_meta, new_raw = store.rotate_key(meta["key_id"])
    assert new_raw != raw
    assert rotated_meta["name"] == "IDE Client"
    assert store.verify_bearer(f"Bearer {raw}") is None
    assert store.verify_bearer(f"Bearer {new_raw}") is not None

    revoked = store.revoke_key(rotated_meta["key_id"])
    assert revoked is not None and revoked["active"] is False
    assert store.verify_bearer(f"Bearer {new_raw}") is None


def test_openai_endpoints_require_auth_and_list_only_completed_runs(openai_client):
    client, _, _, _ = openai_client

    assert client.get("/v1/models").status_code == 401
    assert client.post(
        "/v1/chat/completions",
        json={"model": "run-serve-1", "messages": [{"role": "user", "content": "Hi"}]},
    ).status_code == 401

    created = client.post("/api/v1/serving/keys", json={"name": "local-dev"})
    assert created.status_code == 201
    raw_key = created.json()["api_key"]
    key_id = created.json()["key"]["key_id"]
    headers = {"Authorization": f"Bearer {raw_key}"}

    models_res = client.get("/v1/models", headers=headers)
    assert models_res.status_code == 200
    body = models_res.json()
    assert body["object"] == "list"
    assert [m["id"] for m in body["data"]] == ["run-serve-1"]

    # Unknown / path-traversal model rejected
    assert client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "/etc/passwd", "messages": [{"role": "user", "content": "Hi"}]},
    ).status_code == 404

    # Unmatched /v1/* subpath returns 404 rather than SPA HTML
    missing = client.get("/v1/does-not-exist", headers=headers)
    assert missing.status_code == 404

    # Rotate & revoke via HTTP API
    rotated = client.post(f"/api/v1/serving/keys/{key_id}/rotate")
    assert rotated.status_code == 200
    new_key = rotated.json()["api_key"]
    assert client.get("/v1/models", headers=headers).status_code == 401
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new_key}"}).status_code == 200

    del_res = client.delete(f"/api/v1/serving/keys/{rotated.json()['key']['key_id']}")
    assert del_res.status_code == 200
    assert client.get("/v1/models", headers={"Authorization": f"Bearer {new_key}"}).status_code == 401


def test_openai_chat_completions_sync_stream_and_conflict(openai_client, monkeypatch: pytest.MonkeyPatch):
    client, _, mgr, _ = openai_client

    created = client.post("/api/v1/serving/keys", json={"name": "sdk-test"})
    headers = {"Authorization": f"Bearer {created.json()['api_key']}"}

    monkeypatch.setattr(
        routes_chat,
        "_load_model_for_session",
        lambda _ref, _dev: (object(), SimpleNamespace(chat_template=None), "float32"),
    )
    monkeypatch.setattr(
        routes_chat,
        "_stream_tokens_from_model",
        lambda **kwargs: iter(["Hello ", "OpenAI", "!"]),
    )
    monkeypatch.setattr(
        "prunequest.studio.api.routes_openai._resolve_device",
        lambda _d: "cpu",
    )

    # Non-streaming completion
    sync_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "run-serve-1",
            "messages": [{"role": "user", "content": "Say hi"}],
            "max_tokens": 16,
            "stream": False,
            "device": "cpu",
        },
    )
    assert sync_res.status_code == 200
    sync_body = sync_res.json()
    assert sync_body["object"] == "chat.completion"
    assert sync_body["choices"][0]["message"]["content"] == "Hello OpenAI!"
    assert sync_body["usage"]["completion_tokens"] == 3

    # Streaming SSE completion
    stream_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "model": "run-serve-1",
            "messages": [{"role": "user", "content": "Say hi"}],
            "stream": True,
            "device": "cpu",
        },
    )
    assert stream_res.status_code == 200
    assert "data: [DONE]" in stream_res.text
    chunks = [
        json.loads(line[5:].strip())
        for line in stream_res.text.splitlines()
        if line.startswith("data:") and line[5:].strip() != "[DONE]"
    ]
    assert chunks[0]["object"] == "chat.completion.chunk"
    assert "".join(c["choices"][0]["delta"].get("content", "") for c in chunks) == "Hello OpenAI!"
    assert chunks[-1]["choices"][0]["finish_reason"] == "stop"

    # Busy optimization job blocks /v1/chat/completions with 409
    monkeypatch.setattr(mgr, "get_active_job", lambda: SimpleNamespace(run_id="opt-busy", status="running"))
    busy_res = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={"model": "run-serve-1", "messages": [{"role": "user", "content": "Hi"}]},
    )
    assert busy_res.status_code == 409
