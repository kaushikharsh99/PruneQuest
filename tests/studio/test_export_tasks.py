"""Tests for cancellable async export and prompt-test Studio tasks (#224)."""

from __future__ import annotations

import json
from pathlib import Path
import threading
import time

from fastapi.testclient import TestClient
import pytest

from prunequest.export.quantize import QuantizedExportResult
from prunequest.studio.api import routes_export
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager
from prunequest.studio.workers.export_tasks import ExportTaskManager


@pytest.fixture()
def async_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs_root = tmp_path / "runs"
    run_dir = runs_root / "run-async-1"
    ckpt = run_dir / "best"
    ckpt.mkdir(parents=True)
    (run_dir / "manifest.json").write_text(
        json.dumps({
            "run_id": "run-async-1",
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "checkpoint_directory": str(ckpt),
            "results": {"original_parameters": 500_000_000, "baseline_accuracy": 0.5},
        }),
        encoding="utf-8",
    )
    mgr = JobManager()
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    monkeypatch.setattr(mgr, "list_jobs", lambda: [])
    monkeypatch.setattr(mgr, "get_job", lambda _rid: None)
    task_mgr = ExportTaskManager()
    task_mgr.reset()
    yield TestClient(create_app()), run_dir, task_mgr
    task_mgr.reset()


def _wait_terminal(client: TestClient, run_id: str, task_id: str, timeout: float = 5.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f"/api/v1/runs/{run_id}/tasks/{task_id}").json()
        if body["status"] in ("completed", "failed", "cancelled"):
            return body
        time.sleep(0.02)
    raise AssertionError(f"Task {task_id} did not finish within {timeout}s")


def test_async_quantize_export_completes(async_client, monkeypatch: pytest.MonkeyPatch):
    client, run_dir, _ = async_client

    def fake_export(checkpoint_dir, output_dir, config, device):
        out = Path(output_dir) / f"model-{config.gguf_outtype}.gguf"
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"GGUF")
        meta = Path(output_dir) / "quantization_metadata.json"
        meta.write_text("{}", encoding="utf-8")
        return QuantizedExportResult(
            method=config.method,
            output_path=str(out),
            smoke_passed=True,
            smoke_message=str(out),
            metadata_path=str(meta),
        )

    monkeypatch.setattr(routes_export.QuantizedExporter, "export_quantized", staticmethod(fake_export))
    start = client.post(
        "/api/v1/runs/run-async-1/export/quantize/async",
        json={"method": "gguf", "gguf_outtype": "q8_0", "device": "cpu"},
    )
    assert start.status_code == 202
    task_id = start.json()["task_id"]
    final = _wait_terminal(client, "run-async-1", task_id)
    assert final["status"] == "completed"
    assert final["result"]["method"] == "gguf"
    assert str(run_dir / "exports" / "quantized" / "gguf-q8_0") in final["result"]["output_path"]


def test_async_prompt_test_cancel_and_conflict_guard(async_client, monkeypatch: pytest.MonkeyPatch):
    client, _, _ = async_client
    entered = threading.Event()
    release = threading.Event()

    def slow_generate(model_ref, prompt, max_new_tokens, temperature, device):
        entered.set()
        release.wait(timeout=3.0)
        return {
            "model_ref": model_ref,
            "output_text": "output",
            "latency_ms": 50.0,
            "tokens_generated": 1,
            "tokens_per_sec": 20.0,
            "error": None,
        }

    monkeypatch.setattr(routes_export, "_generate_with_hf", slow_generate)
    start = client.post(
        "/api/v1/runs/run-async-1/prompt-test/async",
        json={"prompt": "Hello", "include_baseline": True, "device": "cpu"},
    )
    assert start.status_code == 202
    task_id = start.json()["task_id"]
    assert entered.wait(timeout=2.0)

    # Concurrent GPU task should be rejected with 409 Conflict
    conflict = client.post(
        "/api/v1/runs/run-async-1/export/quantize/async",
        json={"method": "gguf", "device": "cpu"},
    )
    assert conflict.status_code == 409

    # Cancelling skips baseline and resolves to cancelled
    cancel = client.post(f"/api/v1/runs/run-async-1/tasks/{task_id}/cancel")
    assert cancel.status_code == 200
    assert cancel.json()["status"] in ("cancelling", "cancelled")
    release.set()

    final = _wait_terminal(client, "run-async-1", task_id)
    assert final["status"] == "cancelled"
    assert final["result"] is None
