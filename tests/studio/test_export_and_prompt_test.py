"""Offline unit/API tests for Studio quantized export and prompt smoke-test routes."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient
import pytest

from prunequest.export.quantize import QuantizedExportResult
from prunequest.studio.api import routes_export
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager


def _make_run_dir(runs_root: Path, run_id: str = "run-export-1") -> tuple[Path, Path]:
    run_dir = runs_root / run_id
    ckpt_dir = run_dir / "best_checkpoint"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps({"model_type": "qwen2"}), encoding="utf-8")
    manifest = {
        "schema_version": 1,
        "run_id": run_id,
        "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
        "strategy": "flap",
        "benchmark": "gsm8k",
        "preset": "quick",
        "device": "cpu",
        "status": "completed",
        "retention_target": 0.95,
        "checkpoint_directory": str(ckpt_dir),
        "results": {
            "best_checkpoint": str(ckpt_dir),
            "original_parameters": 500_000_000,
            "final_parameters": 420_000_000,
            "parameters_pruned": 80_000_000,
            "baseline_accuracy": 0.5,
            "final_accuracy": 0.48,
            "accuracy_retention_pct": 96.0,
            "reload_verified": True,
            "elapsed_time_sec": 42.0,
        },
        "created_at": "2026-12-26T10:00:00Z",
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return run_dir, ckpt_dir


@pytest.fixture()
def studio_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    mgr = JobManager()
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    monkeypatch.setattr(mgr, "list_jobs", lambda: [])
    monkeypatch.setattr(mgr, "get_job", lambda _rid: None)
    client = TestClient(create_app())
    return client, runs_root, mgr


def test_export_options_lists_methods_and_existing_exports(studio_client, monkeypatch: pytest.MonkeyPatch):
    client, runs_root, _ = studio_client
    run_dir, _ = _make_run_dir(runs_root)
    existing_dir = run_dir / "exports" / "quantized" / "gguf-q8_0"
    existing_dir.mkdir(parents=True)
    (existing_dir / "quantization_metadata.json").write_text(
        json.dumps(
            {
                "method": "gguf",
                "bits": None,
                "gguf_outtype": "q8_0",
                "output_path": str(existing_dir / "model-q8_0.gguf"),
                "smoke_passed": True,
                "smoke_message": str(existing_dir / "model-q8_0.gguf"),
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(routes_export, "_has_module", lambda name: name == "bitsandbytes")
    monkeypatch.setattr(routes_export, "_gguf_converter_path", lambda: "/usr/bin/convert_hf_to_gguf.py")

    res = client.get("/api/v1/runs/run-export-1/export/options")
    assert res.status_code == 200
    body = res.json()
    assert body["checkpoint_available"] is True
    methods = {m["id"]: m for m in body["methods"]}
    assert set(methods.keys()) == {"gguf", "bnb-4bit", "bnb-8bit", "gptq", "awq"}
    assert methods["gguf"]["available"] is True
    assert methods["bnb-4bit"]["available"] is True
    assert methods["gptq"]["available"] is False
    assert len(body["existing_exports"]) == 1
    assert "ollama_modelfile" in body["existing_exports"][0]["snippets"]
    assert "vllm_command" in body["checkpoint_snippets"]


def test_export_quantize_gguf_returns_snippets(studio_client, monkeypatch: pytest.MonkeyPatch):
    client, runs_root, _ = studio_client
    run_dir, _ = _make_run_dir(runs_root)

    def fake_export(checkpoint_dir, output_dir, config, device):
        gguf_path = Path(output_dir) / f"model-{config.gguf_outtype}.gguf"
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        gguf_path.write_bytes(b"GGUF")
        meta = Path(output_dir) / "quantization_metadata.json"
        meta.write_text("{}", encoding="utf-8")
        return QuantizedExportResult(
            method=config.method,
            output_path=str(gguf_path),
            smoke_passed=True,
            smoke_message=str(gguf_path),
            metadata_path=str(meta),
        )

    monkeypatch.setattr(routes_export.QuantizedExporter, "export_quantized", staticmethod(fake_export))
    res = client.post(
        "/api/v1/runs/run-export-1/export/quantize",
        json={"method": "gguf", "gguf_outtype": "q8_0", "device": "cpu"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["method"] == "gguf"
    assert body["smoke_passed"] is True
    assert str(run_dir / "exports" / "quantized" / "gguf-q8_0") in body["output_path"]
    assert "FROM " in body["snippets"]["ollama_modelfile"]
    assert "llama-cli -m " in body["snippets"]["llama_cpp_command"]


def test_export_quantize_rejects_bad_outtype_and_path_traversal(studio_client):
    client, runs_root, _ = studio_client
    _make_run_dir(runs_root)

    bad_outtype = client.post(
        "/api/v1/runs/run-export-1/export/quantize",
        json={"method": "gguf", "gguf_outtype": "q8_0; rm -rf /"},
    )
    assert bad_outtype.status_code == 400

    escape = client.post(
        "/api/v1/runs/run-export-1/export/quantize",
        json={"method": "bnb-4bit", "checkpoint_path": "/etc/passwd"},
    )
    assert escape.status_code == 400


def test_export_and_prompt_test_block_when_gpu_busy(studio_client, monkeypatch: pytest.MonkeyPatch):
    client, runs_root, mgr = studio_client
    _make_run_dir(runs_root)
    busy_job = SimpleNamespace(run_id="active-run-99", status="running")
    monkeypatch.setattr(mgr, "get_active_job", lambda: busy_job)

    exp_res = client.post(
        "/api/v1/runs/run-export-1/export/quantize",
        json={"method": "gguf"},
    )
    assert exp_res.status_code == 409

    prompt_res = client.post(
        "/api/v1/runs/run-export-1/prompt-test",
        json={"prompt": "Hello"},
    )
    assert prompt_res.status_code == 409


def test_prompt_test_returns_side_by_side_and_handles_baseline_error(studio_client, monkeypatch: pytest.MonkeyPatch):
    client, runs_root, _ = studio_client
    _make_run_dir(runs_root)

    def fake_generate(model_ref, prompt, max_new_tokens, temperature, device):
        if model_ref == "Qwen/Qwen2.5-0.5B-Instruct":
            raise RuntimeError("offline cache miss with token hf_secret1234567890abcd")
        return {
            "model_ref": model_ref,
            "output_text": "Structured pruning removes whole channels or layers.",
            "latency_ms": 120.5,
            "tokens_generated": 8,
            "tokens_per_sec": 66.39,
            "error": None,
        }

    monkeypatch.setattr(routes_export, "_generate_with_hf", fake_generate)

    res = client.post(
        "/api/v1/runs/run-export-1/prompt-test",
        json={"prompt": "Explain pruning.", "max_new_tokens": 32, "temperature": 0.0, "include_baseline": True, "device": "cpu"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["pruned"]["output_text"].startswith("Structured pruning")
    assert body["pruned"]["tokens_generated"] == 8
    assert body["baseline"]["error"] is not None
    assert "hf_secret" not in body["baseline"]["error"]
    assert "[REDACTED]" in body["baseline"]["error"]
