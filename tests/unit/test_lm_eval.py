import pytest
from unittest.mock import MagicMock, patch
from prunequest.benchmarks.lm_eval import LMEvalBenchmarkAdapter
from prunequest.benchmarks.base import EvaluationResult
from prunequest.exceptions import BenchmarkError


def test_lm_eval_list_tasks():
    with patch("prunequest.benchmarks.lm_eval.LM_EVAL_AVAILABLE", True):
        with patch("prunequest.benchmarks.lm_eval.TaskManager") as mock_tm:
            mock_tm.return_value.all_tasks = ["gsm8k", "arc_easy", "arc_challenge", "hellaswag"]
            tasks = LMEvalBenchmarkAdapter.list_available_tasks()
            assert len(tasks) == 4
            filtered = LMEvalBenchmarkAdapter.list_available_tasks("arc")
            assert len(filtered) == 2
            assert "arc_easy" in filtered


def test_lm_eval_get_task_info():
    with patch("prunequest.benchmarks.lm_eval.LM_EVAL_AVAILABLE", True):
        with patch("prunequest.benchmarks.lm_eval.TaskManager") as mock_tm:
            mock_task = MagicMock()
            mock_task.config = {
                "dataset_path": "gsm8k",
                "output_type": "generate_until",
                "metric_list": [{"metric": "exact_match"}],
                "num_fewshot": 0,
            }
            mock_tm.return_value.load_task_or_group.return_value = {"gsm8k": mock_task}

            info = LMEvalBenchmarkAdapter.get_task_info("gsm8k")
            assert info["task_name"] == "gsm8k"
            assert info["dataset_path"] == "gsm8k"
            assert "exact_match" in info["metric_list"]


def test_lm_eval_evaluate():
    with patch("prunequest.benchmarks.lm_eval.LM_EVAL_AVAILABLE", True):
        with patch("prunequest.benchmarks.lm_eval.TaskManager"):
            with patch("prunequest.benchmarks.lm_eval.HFLM"):
                with patch("prunequest.benchmarks.lm_eval.simple_evaluate") as mock_eval:
                    mock_eval.return_value = {
                        "results": {
                            "arc_challenge": {
                                "acc,none": 0.75,
                            }
                        },
                        "samples": {
                            "arc_challenge": [
                                {"arguments": "Q1", "target": "A", "acc": True},
                                {"arguments": "Q2", "target": "B", "acc": False},
                            ]
                        }
                    }
                    adapter = LMEvalBenchmarkAdapter(task_name="arc_challenge")
                    dummy_model = MagicMock()
                    dummy_tok = MagicMock()

                    result = adapter.evaluate(dummy_model, dummy_tok, max_samples=2, device="cpu")
                    assert isinstance(result, EvaluationResult)
                    assert result.total == 2
                    assert result.accuracy == 0.75
                    assert result.correct == 1
                    assert len(result.records) == 2
                    assert adapter.metric_direction == "higher"


def test_lm_eval_lower_is_better_metric():
    with patch("prunequest.benchmarks.lm_eval.LM_EVAL_AVAILABLE", True):
        with patch("prunequest.benchmarks.lm_eval.TaskManager"):
            with patch("prunequest.benchmarks.lm_eval.HFLM"):
                with patch("prunequest.benchmarks.lm_eval.simple_evaluate") as mock_eval:
                    mock_eval.return_value = {
                        "results": {
                            "wikitext": {
                                "word_perplexity,none": 15.4,
                            }
                        },
                        "samples": {
                            "wikitext": [
                                {"arguments": "Sample 1", "target": ""},
                                {"arguments": "Sample 2", "target": ""},
                            ]
                        }
                    }
                    adapter = LMEvalBenchmarkAdapter(task_name="wikitext")
                    dummy_model = MagicMock()
                    dummy_tok = MagicMock()

                    result = adapter.evaluate(dummy_model, dummy_tok, max_samples=2, device="cpu")
                    assert result.accuracy == 15.4
                    assert adapter.metric_direction == "lower"
                    assert result.correct == 0  # No concept of correct count for perplexity


def test_lm_eval_uninstalled_behavior():
    with patch("prunequest.benchmarks.lm_eval.LM_EVAL_AVAILABLE", False):
        with patch("prunequest.benchmarks.lm_eval.TaskManager", None):
            with pytest.raises(BenchmarkError, match="lm-evaluation-harness is not installed"):
                LMEvalBenchmarkAdapter(task_name="gsm8k")

            assert LMEvalBenchmarkAdapter.list_available_tasks() == []
            info = LMEvalBenchmarkAdapter.get_task_info("gsm8k")
            assert "error" in info
            assert "lm-evaluation-harness is not installed" in info["error"]


def test_lm_eval_rejects_dummy_calibration():
    with patch("prunequest.benchmarks.lm_eval.LM_EVAL_AVAILABLE", True):
        adapter = LMEvalBenchmarkAdapter(task_name="arc_challenge")
        with pytest.raises(BenchmarkError, match="does not provide automatic calibration data"):
            adapter.load_data()


def test_lm_eval_resolve_metric_ignores_stderr_and_bool():
    with patch("prunequest.benchmarks.lm_eval.LM_EVAL_AVAILABLE", True):
        adapter = LMEvalBenchmarkAdapter(task_name="gsm8k")
        val, name, direction = adapter._resolve_metric(
            {
                "alias": "gsm8k",
                "is_valid": True,
                "exact_match_stderr,strict-match": 0.012,
                "exact_match,strict-match": 0.84,
            }
        )
        assert val == 0.84
        assert name == "exact_match,strict-match"
        assert direction == "higher"


@pytest.fixture
def harness(monkeypatch):
    """Index metadata is available before any task or model is loaded."""
    from types import SimpleNamespace
    from prunequest.benchmarks import lm_eval, registry

    configs = {
        "wiki": {"metric_list": [{"metric": "word_perplexity"}, {"metric": "bits_per_byte"}]},
        "custom": {"metric_list": [{"metric": "error_rate", "higher_is_better": False}]},
        "quiz": {
            "dataset_path": "org/questions",
            "metric_list": [{"metric": "acc"}, {"metric": "exact_match"}],
            "validation_split": "validation",
            "test_split": "test",
        },
    }
    task = MagicMock()
    task.has_test_docs.return_value = False
    task.has_validation_docs.return_value = True
    manager = SimpleNamespace(
        task_index={name: SimpleNamespace(cfg=cfg) for name, cfg in configs.items()},
        load=MagicMock(return_value={"tasks": {"quiz": task}}),
    )
    evaluate = MagicMock()
    monkeypatch.setattr(registry, "LM_EVAL_AVAILABLE", True)
    monkeypatch.setattr(lm_eval, "LM_EVAL_AVAILABLE", True)
    monkeypatch.setattr(lm_eval, "TaskManager", lambda: manager)
    monkeypatch.setattr(lm_eval, "HFLM", MagicMock())
    monkeypatch.setattr(lm_eval, "simple_evaluate", evaluate)
    return SimpleNamespace(configs=configs, manager=manager, task=task, evaluate=evaluate)


@pytest.mark.parametrize("task,metric,expected", [
    ("wiki", None, "word_perplexity"),
    ("custom", None, "error_rate"),
    ("wiki", "bits_per_byte,none", "bits_per_byte,none"),
    ("unindexed", "loss", "loss"),
])
def test_metric_direction_before_evaluation(harness, task, metric, expected):
    adapter = LMEvalBenchmarkAdapter(task, primary_metric=metric)
    assert adapter.metric_name == expected
    assert adapter.metric_direction == "lower"
    harness.manager.load.assert_not_called()
    harness.evaluate.assert_not_called()


def test_explicit_metric_never_silently_falls_back(harness):
    adapter = LMEvalBenchmarkAdapter("quiz", primary_metric="exact_match")
    results = {"acc,none": 0.9, "exact_match,strict": 0.4}
    assert adapter._resolve_metric(results) == (0.4, "exact_match,strict", "higher")
    with pytest.raises(BenchmarkError, match="exact_match"):
        adapter._resolve_metric({"acc,none": 0.9, "exact_match_stderr,none": 0.05})
    results["exact_match,loose"] = 0.8
    with pytest.raises(BenchmarkError, match="ambiguous"):
        adapter._resolve_metric(results)
    explicit = LMEvalBenchmarkAdapter("quiz", primary_metric="exact_match,loose")
    assert explicit._resolve_metric(results) == (0.8, "exact_match,loose", "higher")


def test_filtered_records_match_selected_metric_and_split(harness):
    adapter = LMEvalBenchmarkAdapter("quiz", primary_metric="exact_match,strict")
    adapter.configure_partitions(acceptance_samples=3)
    harness.evaluate.return_value = {
        "results": {"quiz": {"acc,none": 1.0, "exact_match,strict": 0.5}},
        "samples": {"quiz": [
            {"doc_id": 1, "filter": "loose", "acc": 1, "exact_match": 1, "resps": [["blue"]]},
            {"doc_id": 1, "filter": "strict", "acc": 1, "exact_match": 0, "resps": [["dark blue"]]},
            {"doc_id": 2, "filter": "strict", "acc": 1, "exact_match": 1, "resps": [["red"]]},
        ]},
    }
    tokenizer = MagicMock()
    tokenizer.encode.side_effect = lambda text, add_special_tokens: text.split()
    result = adapter.evaluate(object(), tokenizer, split_name="dev", max_samples=8, device="cpu")
    harness.task.set_config.assert_called_once_with("test_split", None)
    assert harness.evaluate.call_args.kwargs["tasks"] == [harness.task]
    assert harness.evaluate.call_args.kwargs["limit"] == 3
    assert (result.total, result.correct, result.total_tokens) == (2, 1, 3)
    assert [row["is_correct"] for row in result.records] == [False, True]
    assert result.records[0]["generated_text"] == "dark blue"


def test_harness_effective_count_is_not_requested_limit(harness):
    harness.evaluate.return_value = {
        "results": {"quiz": {"acc,none": 0.5}},
        "n-samples": {"quiz": {"original": 6, "effective": 4}},
    }
    adapter = LMEvalBenchmarkAdapter("quiz")
    result = adapter.evaluate(object(), object(), split_name="test", max_samples=16, device="cpu")
    assert (result.total, result.correct) == (4, 2)
    assert harness.evaluate.call_args.kwargs["tasks"] == ["quiz"]
    with pytest.raises(BenchmarkError, match="calibration"):
        adapter.evaluate(object(), object(), split_name="calibration", device="cpu")


def test_dev_does_not_fall_back_to_test(harness):
    harness.configs["quiz"]["validation_split"] = None
    adapter = LMEvalBenchmarkAdapter("quiz")
    with pytest.raises(BenchmarkError, match="validation"):
        adapter.evaluate(object(), object(), split_name="dev", device="cpu")
    harness.evaluate.assert_not_called()


@pytest.mark.parametrize("strategy", ["flap", "joint"])
def test_harness_optimizer_setup(harness, tmp_path, strategy):
    from types import SimpleNamespace
    from prunequest.flap.config import FLAPConfig
    from prunequest.flap.core.optimizer import FLAPOptimizer
    from prunequest.models.registry import ModelRegistry
    from prunequest.sweep.config import JointSweepConfig
    from prunequest.sweep.optimizer import JointIncrementalOptimizer

    config_type, optimizer_type, factory = (
        (FLAPConfig, FLAPOptimizer, "create_adapter")
        if strategy == "flap" else (JointSweepConfig, JointIncrementalOptimizer, "get_adapter")
    )
    config = config_type(output_dir=str(tmp_path / strategy))
    config.model.device = "cpu"
    config.evaluation.benchmark = "lm_eval:wiki"
    with patch.object(ModelRegistry, factory) as create:
        with pytest.raises(BenchmarkError, match="lower-is-better"):
            optimizer_type(config)
        config.evaluation.benchmark = "lm_eval:quiz"
        config.evaluation.primary_metric = "exact_match"
        config.calibration.dataset_name = "org/questions"
        with pytest.raises(BenchmarkError, match="calibration"):
            optimizer_type(config)
        create.assert_not_called()

        # Exactly enough local rows for calibration and screening. Dev comes from the harness.
        data = tmp_path / "train.jsonl"
        data.write_text('{"question":"A"}\n{"question":"B"}\n{"question":"C"}\n')
        config.calibration.dataset_name = str(data)
        config.calibration.num_samples = 2
        config.calibration.screening_samples = 1
        config.calibration.acceptance_samples = 6
        create.return_value.load.return_value = (SimpleNamespace(layers=[], parameters=lambda: []), MagicMock())
        optimizer = optimizer_type(config)
        optimizer.initialize()
        calibration = optimizer.splits["calibration"] if strategy == "flap" else optimizer.calibration_samples
        assert len(calibration) == 2
        harness.evaluate.return_value = {
            "results": {"quiz": {"acc,none": 1.0, "exact_match,none": 0.5}},
            "n-samples": {"quiz": {"effective": 6}},
        }
        result = optimizer._evaluate_benchmark()
        assert (result.total, result.correct, result.accuracy) == (6, 3, 0.5)
        assert harness.evaluate.call_args.kwargs["limit"] == 6


def test_external_calibration_only_requests_configured_split(harness):
    from prunequest.flap.calibration.dataset import DatasetManager

    adapter = LMEvalBenchmarkAdapter("quiz")
    with pytest.raises(BenchmarkError, match="test"):
        adapter.validate_calibration("other", "test")
    with pytest.raises(BenchmarkError, match="calibration"):
        adapter.validate_calibration("lm-eval:other", "train")

    manager = DatasetManager("org/training", "small")
    with patch("prunequest.flap.calibration.dataset.load_dataset") as load:
        load.return_value = [{"question": "A"}, {"question": "B"}]
        splits = manager.load_and_partition(1, 1, 0, split="extra")
        load.assert_called_once_with("org/training", "small", split="extra")
    assert splits["calibration"][0].question != splits["screening"][0].question
    assert splits["acceptance"] == splits["test"] == []


def test_no_invented_counts_or_correct_answers_for_loss(harness):
    adapter = LMEvalBenchmarkAdapter("wiki", primary_metric="word_perplexity")
    harness.evaluate.return_value = {
        "results": {"wiki": {"acc,none": 0.8, "word_perplexity,none": 12.5}},
    }
    result = adapter.evaluate(object(), object(), split_name="full", max_samples=99, device="cpu")
    assert (result.accuracy, result.total, result.correct) == (12.5, 0, 0)
    harness.evaluate.return_value["samples"] = {"wiki": [{"acc": 1, "num_tokens": 7}]}
    result = adapter.evaluate(object(), object(), split_name="full", device="cpu")
    assert (result.total, result.correct, result.total_tokens) == (1, 0, 7)
    assert result.records[0]["is_correct"] is None
