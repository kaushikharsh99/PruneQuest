"""Studio must not offer a benchmark the registry cannot load."""

from fastapi.testclient import TestClient
import pytest

from prunequest.benchmarks import registry
from prunequest.studio.server import create_app


@pytest.mark.parametrize("lm_eval_available", [False, True])
def test_catalog_marks_lm_eval_benchmarks(monkeypatch, lm_eval_available):
    monkeypatch.setattr(registry, "LM_EVAL_AVAILABLE", lm_eval_available)
    response = TestClient(create_app()).get("/api/v1/benchmarks")
    assert response.status_code == 200
    entries = response.json()
    by_name = {item["name"]: item for item in entries}
    assert len(entries) == len(by_name)

    assert by_name["gsm8k"]["available"] is True
    assert by_name["gsm8k"]["requires_extra"] is None
    for name in ("arc_challenge", "arc_easy", "hellaswag", "mmlu", "truthfulqa_mc2", "winogrande"):
        assert by_name[name]["available"] is lm_eval_available
        assert by_name[name]["requires_extra"] == "eval"
        # CLI callers still only see benchmarks available in their environment.
        assert (name in registry.BenchmarkRegistry.list_benchmarks()) is lm_eval_available


def test_catalog_respects_native_benchmark_precedence(monkeypatch):
    monkeypatch.setattr(registry, "LM_EVAL_AVAILABLE", True)
    monkeypatch.setitem(
        registry.BenchmarkRegistry._native_registry, "mmlu", registry.GSM8KBenchmark
    )

    entries = TestClient(create_app()).get("/api/v1/benchmarks").json()
    mmlu = next(item for item in entries if item["name"] == "mmlu")
    assert mmlu["available"] is True
    assert mmlu["requires_extra"] is None
