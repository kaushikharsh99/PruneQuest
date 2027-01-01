"""Offline tests for Studio dataset upload, safe prompt-template preview,
and 5-sample baseline sanity dry-run (#236)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from prunequest.studio.api import routes_benchmarks
from prunequest.studio.server import create_app
from prunequest.studio.workers import JobManager


@pytest.fixture()
def dataset_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    datasets_dir = tmp_path / "datasets"
    runs_root = tmp_path / "runs"
    runs_root.mkdir()
    monkeypatch.setenv("PRUNEQUEST_DATASETS_DIR", str(datasets_dir))
    mgr = JobManager()
    monkeypatch.setattr(mgr, "runs_root", str(runs_root))
    monkeypatch.setattr(mgr, "get_active_job", lambda: None)
    return TestClient(create_app()), datasets_dir, mgr


def test_upload_list_and_delete_dataset_with_safety_checks(dataset_client):
    client, datasets_dir, _ = dataset_client
    payload = (
        json.dumps({"question": "What is 2+2?", "answer": "4"}) + "\n"
        + json.dumps({"question": "What is 3+5?", "answer": "8"}) + "\n"
    ).encode("utf-8")

    # Bad extension rejected
    bad_ext = client.post(
        "/api/v1/datasets/upload",
        headers={"X-Filename": "evil.py"},
        content=b"print('nope')",
    )
    assert bad_ext.status_code == 400

    # Empty upload rejected
    empty = client.post(
        "/api/v1/datasets/upload",
        headers={"X-Filename": "empty.jsonl"},
        content=b"",
    )
    assert empty.status_code == 400

    # Path traversal stripped and file confined inside datasets_dir
    uploaded = client.post(
        "/api/v1/datasets/upload",
        headers={"X-Filename": "../../math_quiz.jsonl"},
        content=payload,
    )
    assert uploaded.status_code == 201
    body = uploaded.json()
    saved_path = Path(body["path"]).resolve()
    assert saved_path.parent == datasets_dir.resolve()
    assert saved_path.is_file()

    listed = client.get("/api/v1/datasets/uploaded")
    assert listed.status_code == 200
    assert [f["filename"] for f in listed.json()["files"]] == [body["filename"]]

    # Delete traversal rejected (both normalized and percent-encoded)
    assert client.delete("/api/v1/datasets/uploaded/%2e%2e").status_code == 400
    assert client.delete("/api/v1/datasets/uploaded/..").status_code in (400, 404, 405)

    deleted = client.delete(f"/api/v1/datasets/uploaded/{body['filename']}")
    assert deleted.status_code == 200
    assert not saved_path.exists()


def test_template_preview_renders_safely_without_format_injection(dataset_client, tmp_path: Path):
    client, _, _ = dataset_client
    ds_file = tmp_path / "qa.jsonl"
    ds_file.write_text(
        json.dumps({"question": "Capital of France?", "answer": "Paris"}) + "\n",
        encoding="utf-8",
    )
    res = client.post(
        "/api/v1/datasets/template-preview",
        json={
            "source": str(ds_file),
            "prompt_template": "Q: {input}\nHint: {input.__class__}\nA:",
            "limit": 3,
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["template_applied"] is True
    sample = body["samples"][0]
    assert "Q: Capital of France?" in sample["rendered_prompt"]
    # Literal substitution keeps `{input.__class__}` inert instead of evaluating attributes
    assert "{input.__class__}" in sample["rendered_prompt"]


def test_baseline_sanity_check_scores_and_flags_zero_match(dataset_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    client, _, mgr = dataset_client
    ds_file = tmp_path / "math.jsonl"
    rows = [
        {"question": "2+2", "answer": "#### 4"},
        {"question": "3+5", "answer": "#### 8"},
        {"question": "10-3", "answer": "#### 7"},
    ]
    ds_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # 1. Partial match (2/3)
    answers = iter(["The answer is 4", "#### 9", "7"])
    monkeypatch.setattr(routes_benchmarks, "_generate_sanity_prediction", lambda **kwargs: next(answers))
    res = client.post(
        "/api/v1/datasets/sanity-check",
        json={
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "source": str(ds_file),
            "scorer": "gsm8k",
            "sample_limit": 5,
            "device": "cpu",
        },
    )
    assert res.status_code == 200
    body = res.json()
    assert body["samples_checked"] == 3
    assert body["correct_count"] == 2
    assert body["all_zero_warning"] is False

    # 2. All zero match raises actionable warning
    monkeypatch.setattr(routes_benchmarks, "_generate_sanity_prediction", lambda **kwargs: "wrong")
    zero_res = client.post(
        "/api/v1/datasets/sanity-check",
        json={
            "model_id": "Qwen/Qwen2.5-0.5B-Instruct",
            "source": str(ds_file),
            "scorer": "gsm8k",
            "sample_limit": 5,
            "device": "cpu",
        },
    )
    assert zero_res.status_code == 200
    assert zero_res.json()["all_zero_warning"] is True
    assert zero_res.json()["warning"] is not None

    # 3. GPU busy returns 409
    monkeypatch.setattr(mgr, "get_active_job", lambda: SimpleNamespace(run_id="busy-1", status="running"))
    busy = client.post(
        "/api/v1/datasets/sanity-check",
        json={"model_id": "Qwen/Qwen2.5-0.5B-Instruct", "source": str(ds_file)},
    )
    assert busy.status_code == 409


@pytest.mark.parametrize("source_type", ["tool_auto", "tool_explicit", "needle"])
def test_agentic_sanity_check_rejects_truncated_preview_scoring(
    dataset_client, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, source_type: str
):
    client, _, _ = dataset_client
    def unexpected_generation(**kwargs):
        pytest.fail("Truncated tool/needle prompt must never reach model generation")
    monkeypatch.setattr(routes_benchmarks, "_generate_sanity_prediction", unexpected_generation)
    if source_type == "needle":
        source = "long_context_retrieval"
        scorer = None
    else:
        path = tmp_path / "tools.jsonl"
        path.write_text(json.dumps({
            "question": "Lookup id " + "long request " * 50,
            "answer": {"name": "lookup", "arguments": {"id": 8, "text": "x" * 200}},
        }) + "\n", encoding="utf-8")
        source = str(path)
        scorer = "tool_call_accuracy" if source_type == "tool_explicit" else None
    request = {"model_id": "unused-local-model", "source": source, "sample_limit": 1, "device": "cpu"}
    if scorer:
        request["scorer"] = scorer
    res = client.post("/api/v1/datasets/sanity-check", json=request)
    assert res.status_code == 400
    assert "truncated previews" in res.json()["detail"]
