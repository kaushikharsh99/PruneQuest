"""Tests for Issue #115: Studio run deletion, artifact inspection, dynamic benchmarks, and CLI parity."""

import json
from unittest.mock import patch

from fastapi.testclient import TestClient

from prunequest.benchmarks.registry import BenchmarkRegistry
from prunequest.benchmarks.gsm8k import GSM8KBenchmark
from prunequest.studio.schemas import OptimizationPreflightRequest, StartOptimizationRequest
from prunequest.studio.server import create_app


def test_dynamic_benchmarks_from_registry(monkeypatch):
    monkeypatch.setitem(BenchmarkRegistry._native_registry, "custom_bench", GSM8KBenchmark)
    app = create_app()
    client = TestClient(app)
    res = client.get("/api/v1/benchmarks")

    assert res.status_code == 200
    names = [b["name"] for b in res.json()]
    assert "gsm8k" in names
    assert "custom_bench" in names


def test_run_artifacts_and_delete_endpoint(tmp_path):
    run_dir = tmp_path / "run_123"
    run_dir.mkdir()
    (run_dir / "resolved_config.yaml").write_text("model:\n  model_id: dummy\n", encoding="utf-8")
    (run_dir / "history.csv").write_text("iteration_id,accuracy\nbaseline,0.8\n", encoding="utf-8")
    (run_dir / "pareto_frontier.json").write_text(json.dumps([{"params": 100, "accuracy": 0.8}]), encoding="utf-8")

    app = create_app()
    client = TestClient(app)

    with patch("prunequest.studio.api.routes_runs._resolve_run", return_value=(run_dir, None)):
        art_res = client.get("/api/v1/runs/run_123/artifacts")
    assert art_res.status_code == 200
    art = art_res.json()
    assert "model_id: dummy" in art["resolved_config_yaml"]
    assert "baseline,0.8" in art["history_csv"]
    assert "0.8" in art["pareto_frontier_json"]

    with patch("prunequest.studio.api.routes_runs._resolve_run", return_value=(run_dir, None)):
        del_res = client.delete("/api/v1/runs/run_123")
    assert del_res.status_code == 200
    assert del_res.json()["status"] == "deleted"
    assert not run_dir.exists()


def test_cli_parity_schema_fields():
    req = StartOptimizationRequest(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        calibration_dataset="wikitext",
        metric="math_verify",
        split="validation",
        model_revision="v1.0",
    )
    assert req.calibration_dataset == "wikitext"
    assert req.metric == "math_verify"
    assert req.split == "validation"
    assert req.model_revision == "v1.0"

    pre = OptimizationPreflightRequest(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        calibration_dataset="wikitext",
        metric="math_verify",
        split="validation",
        model_revision="v1.0",
    )
    assert pre.split == "validation"
    assert pre.model_revision == "v1.0"
