from unittest.mock import patch

import pytest

from prunequest.benchmarks.registry import BenchmarkRegistry, NativeBenchmark
from prunequest.exceptions import BenchmarkError


@pytest.mark.parametrize("prefix", ["lm_eval:", "lm-eval:"])
def test_prefix_explicitly_selects_harness_even_for_native_task(prefix):
    with patch("prunequest.benchmarks.registry.LM_EVAL_AVAILABLE", True):
        with patch("prunequest.benchmarks.registry.LMEvalBenchmarkAdapter") as adapter:
            benchmark = BenchmarkRegistry.get_benchmark(f"{prefix}gsm8k", seed=13, num_fewshot=2, batch_size=3)
    assert benchmark is adapter.return_value
    adapter.assert_called_once_with(task_name="gsm8k", primary_metric=None, seed=13, num_fewshot=2, batch_size=3)


@pytest.mark.parametrize("kind", ["non-yaml file", "directory", "yaml directory"])
def test_existing_non_spec_path_is_rejected(tmp_path, kind):
    path = tmp_path / ("dummy.yaml" if kind == "yaml directory" else "dummy.json")
    if kind == "non-yaml file":
        path.write_text("{}", encoding="utf-8")
    else:
        path.mkdir()

    with pytest.raises(BenchmarkError, match="YAML benchmark spec"):
        BenchmarkRegistry.get_benchmark(str(path))


@pytest.mark.parametrize("suffix", [".yaml", ".yml"])
def test_existing_yaml_spec_still_loads(tmp_path, suffix):
    path = tmp_path / f"benchmark{suffix}"
    path.write_text("name: local-fixture\ndataset:\n  source: json\n  path: local-fixture.json\n", encoding="utf-8")

    benchmark = BenchmarkRegistry.get_benchmark(str(path))

    assert isinstance(benchmark, NativeBenchmark)
    assert benchmark.spec.name == "local-fixture"
