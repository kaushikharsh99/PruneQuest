"""Tests for Batch C: #78 (perf benchmark), #79 (holdout evaluation), #80 (baseline cache)."""

import json
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from transformers import LlamaConfig, LlamaForCausalLM

from prunequest.benchmarks.cache import BaselineCache
from prunequest.orchestrator.optimizer import UnifiedOptimizer
from prunequest.orchestrator.strategy import PruningStrategy
from prunequest.reporting.perf_benchmark import InferencePerfBenchmarker, PerfBenchmarkConfig


def test_issue_78_inference_perf_benchmark_deterministic_harness(tmp_path):
    cfg_base = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    cfg_pruned = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=16, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    base_model = LlamaForCausalLM(cfg_base)
    pruned_model = LlamaForCausalLM(cfg_pruned)
    tok = SimpleNamespace(pad_token_id=0, eos_token_id=1)

    p_cfg = PerfBenchmarkConfig(warmup_runs=1, repeat_runs=2, prompt_length=8, max_new_tokens=4, device="cpu")
    m_base = InferencePerfBenchmarker.measure_model(base_model, tok, p_cfg)
    m_pruned = InferencePerfBenchmarker.measure_model(pruned_model, tok, p_cfg)

    assert m_base.prefill_latency_ms >= 0.0
    assert m_base.decode_tokens_per_sec > 0.0
    out_file = tmp_path / "perf_benchmark.json"
    comp = InferencePerfBenchmarker.write_comparison(m_base, m_pruned, str(out_file))
    assert out_file.is_file()
    assert "decode_speedup_x" in comp
    assert comp["baseline"]["prompt_length"] == 8


def test_issue_80_baseline_cache_hit_and_miss(tmp_path):
    cache = BaselineCache(cache_dir=str(tmp_path))
    k1 = BaselineCache.build_key("m1", "rev1", "m1", "gsm8k", "dev", "exact_match", 128, False, 0.0, 50, 42)
    k2 = BaselineCache.build_key("m1", "rev2", "m1", "gsm8k", "dev", "exact_match", 128, False, 0.0, 50, 42)
    assert k1 != k2
    assert cache.get(k1) is None

    cache.set(k1, {"baseline_accuracy": 0.85})
    assert cache.get(k1) == {"baseline_accuracy": 0.85}
    assert cache.get(k2) is None


def test_issue_79_holdout_evaluation_only_runs_on_final_checkpoint(tmp_path):
    run_dir = tmp_path / "run_79"
    best_dir = run_dir / "best"
    best_dir.mkdir(parents=True)
    (best_dir / "config.json").write_text("{}", encoding="utf-8")

    plan = SimpleNamespace(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        model_type="qwen2",
        architecture_class="decoder_only_dense",
        layers=24,
        hidden_size=896,
        intermediate_size=4864,
        benchmark="gsm8k",
        strategy=PruningStrategy.BLOCK,
        strategy_reason="test",
        preset=SimpleNamespace(name="quick", value="quick", calibration_samples=8, screening_samples=4, acceptance_samples=8),
        retention=0.99,
        device="cpu",
        device_name="CPU",
        free_vram_gb=16.0,
        parameter_count=500_000_000,
        weights_gb=1.0,
        working_memory_gb=2.0,
        disk_needed_gb=2.0,
        free_disk_gb=50.0,
        output_dir=str(run_dir),
        calibration_samples=8,
        screening_samples=4,
        acceptance_samples=8,
        max_iterations=1,
        batch_size=1,
        dataset=None,
        dataset_format=None,
        dataset_task_type=None,
        dataset_scorer=None,
        warnings=[],
        disk_sufficient=True,
        inspection_report=None,
    )
    mock_cfg = MagicMock()
    mock_cfg.to_yaml = MagicMock()
    mock_ctrl = MagicMock()
    mock_ctrl.baseline_accuracy = 0.8
    mock_ctrl.baseline_params = 100
    mock_ctrl.run.return_value = {
        "best_checkpoint": str(best_dir),
        "original_params": 100,
        "final_params": 80,
        "baseline_accuracy": 0.8,
        "final_accuracy": 0.79,
        "status": "completed",
    }

    holdout_bench = MagicMock()
    holdout_bench.metric_name = "accuracy"
    holdout_bench.load_data.return_value = {"test": ["s1", "s2"]}
    holdout_bench.evaluate.return_value = SimpleNamespace(accuracy=0.75, total=2, correct=1)

    with patch("prunequest.orchestrator.optimizer.PreflightChecker.plan", return_value=plan), \
         patch("prunequest.orchestrator.optimizer.AutoConfigBuilder.build", return_value=(mock_cfg, PruningStrategy.BLOCK, plan.preset, "cpu", str(run_dir))), \
         patch("prunequest.core.controller.SearchController", return_value=mock_ctrl), \
         patch("prunequest.orchestrator.optimizer.CheckpointValidator.validate", return_value=(True, "ok")), \
         patch("prunequest.benchmarks.registry.BenchmarkRegistry.get_benchmark", return_value=holdout_bench), \
         patch("transformers.AutoTokenizer.from_pretrained", return_value=MagicMock()), \
         patch("transformers.AutoModelForCausalLM.from_pretrained", return_value=MagicMock()):
        res = UnifiedOptimizer.optimize(
            model="Qwen/Qwen2.5-0.5B-Instruct",
            output=str(run_dir),
            device="cpu",
            no_progress=True,
            holdout_dataset="arc_challenge",
            holdout_split="test",
        )

    assert res.status == "completed"
    holdout_bench.evaluate.assert_called_once()
    results_json = json.loads((run_dir / "results.json").read_text(encoding="utf-8"))
    assert results_json["holdout_evaluation"]["holdout_dataset"] == "arc_challenge"
    assert results_json["holdout_evaluation"]["score"] == 0.75
