import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from prunequest.studio.api.routes_benchmarks import router


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(router)
    return TestClient(app)


def test_inspect_and_preview_honor_selected_split(client, tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({
        "train": [{"question": "train question", "answer": "train answer"}],
        "test": [{"prompt": "test question", "completion": "test answer"}],
    }), encoding="utf-8")

    for split in ("train", "test"):
        payload = {"source": str(path), "split": split}
        inspected = client.post("/api/v1/datasets/inspect", json=payload)
        preview = client.post("/api/v1/datasets/preview", json=payload)
        assert inspected.status_code == 200
        assert preview.status_code == 200
        assert inspected.json()["sample_preview"][0]["raw_input"] == f"{split} question"
        assert preview.json()["samples"][0]["raw_input"] == f"{split} question"
        assert preview.json()["samples"][0]["target"] == f"{split} answer"


def test_unknown_split_returns_error(client, tmp_path):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps({"train": [{"question": "q", "answer": "a"}]}), encoding="utf-8")
    for endpoint in ("inspect", "preview"):
        result = client.post(f"/api/v1/datasets/{endpoint}", json={"source": str(path), "split": "missing"})
        assert result.status_code == 400
        assert "missing" in result.json()["detail"]


def test_directory_split_and_default_selection(client, tmp_path):
    for split in ("train", "test"):
        (tmp_path / f"{split}.jsonl").write_text(
            json.dumps({"question": f"{split} question", "answer": f"{split} answer"}) + "\n",
            encoding="utf-8",
        )
    for split in ("train", "test"):
        response = client.post("/api/v1/datasets/preview", json={"source": str(tmp_path), "split": split})
        assert response.status_code == 200
        assert response.json()["samples"][0]["raw_input"] == f"{split} question"
    default = client.post("/api/v1/datasets/preview", json={"source": str(tmp_path)})
    assert default.status_code == 200
    assert default.json()["samples"][0]["raw_input"] == "test question"
    missing = client.post("/api/v1/datasets/preview", json={"source": str(tmp_path), "split": "missing"})
    assert missing.status_code == 400


def test_flat_file_rejects_named_split(client, tmp_path):
    path = tmp_path / "dataset.jsonl"
    path.write_text(json.dumps({"question": "q", "answer": "a"}) + "\n", encoding="utf-8")
    for endpoint in ("inspect", "preview"):
        result = client.post(f"/api/v1/datasets/{endpoint}", json={"source": str(path), "split": "test"})
        assert result.status_code == 400


def test_benchmark_spec_passes_selected_split_to_dataset(client, tmp_path):
    dataset = tmp_path / "data.json"
    dataset.write_text(json.dumps({
        "train": [{"question": "train question", "answer": "a"}],
        "test": [{"question": "test question", "answer": "b"}],
    }), encoding="utf-8")
    spec = tmp_path / "benchmark.yaml"
    spec.write_text(f"name: local\ndataset:\n  path: '{dataset.as_posix()}'\n", encoding="utf-8")
    response = client.post("/api/v1/datasets/preview", json={"source": str(spec), "split": "test"})
    assert response.status_code == 200
    assert response.json()["samples"][0]["raw_input"] == "test question"


def test_huggingface_preview_uses_split_for_schema_and_rows(client):
    builder = SimpleNamespace(info=SimpleNamespace(splits={
        "train": SimpleNamespace(num_examples=1), "test": SimpleNamespace(num_examples=1),
    }))
    def load_dataset(*args, **kwargs):
        assert kwargs["split"] == "test"
        return SimpleNamespace(take=lambda limit: [{"prompt": "test question", "completion": "test answer"}])

    with patch("datasets.load_dataset_builder", return_value=builder), patch("datasets.load_dataset", side_effect=load_dataset):
        response = client.post("/api/v1/datasets/preview", json={"source": "example/dataset", "split": "test"})
    assert response.status_code == 200
    assert response.json()["samples"][0]["raw_input"] == "test question"
    assert response.json()["samples"][0]["target"] == "test answer"
