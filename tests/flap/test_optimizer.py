from unittest.mock import MagicMock, patch
import json
import torch
from prunequest.flap.config import FLAPConfig, PruningConfig, ModelConfig
from prunequest.flap.core.optimizer import FLAPOptimizer
from prunequest.flap.evaluation.base import EvaluationResult
from prunequest.flap.calibration.dataset import DatasetSample
import pytest


def test_optimizer_retention_rejection(tmp_path):
    out_dir = str(tmp_path / "test_run")
    cfg = FLAPConfig(
        model=ModelConfig(model_id="test_model", device="cpu"),
        pruning=PruningConfig(initial_step_ratio=0.05, minimum_step_ratio=0.02, retention=0.99, max_candidate_evaluations=2),
        output_dir=out_dir,
    )

    optimizer = FLAPOptimizer(cfg)

    # Mock adapter and model
    mock_adapter = MagicMock()
    mock_adapter.count_parameters.return_value = 1000
    mock_model = MagicMock()
    mock_tok = MagicMock()
    mock_adapter.load.return_value = (mock_model, mock_tok)

    # Mock dataset
    optimizer.adapter = mock_adapter
    optimizer.model = mock_model
    optimizer.tokenizer = mock_tok
    optimizer.splits = {
        "calibration": [],
        "screening": [MagicMock()],
        "acceptance": [MagicMock()],
    }
    optimizer.baseline_accuracy = 1.0
    optimizer.baseline_loss = 1.0
    optimizer.baseline_params = 1000
    optimizer.importance_scores = {0: torch.ones(10)}

    with patch("prunequest.flap.models.registry.ModelRegistry.create_adapter", return_value=mock_adapter):
        with patch.object(optimizer.dataset_manager, "load_and_partition", return_value=optimizer.splits):
            with patch.object(optimizer, "run_profiling", return_value=optimizer.importance_scores):
                with patch("prunequest.flap.pruning.slicer.MLPSlicer.apply_plan"):
                    with patch("prunequest.flap.pruning.manager.PruningStateManager.backup_mlp_weights"):
                        with patch("prunequest.flap.pruning.manager.PruningStateManager.restore_mlp_weights") as mock_restore:
                            with patch("prunequest.flap.evaluation.screening.ProxyScreeningEvaluator.evaluate_loss") as mock_screen:
                                with patch.object(optimizer.benchmark, "evaluate") as mock_eval:
                                    # Screening passes
                                    mock_screen.return_value = EvaluationResult(total=1, correct=0, accuracy=0.0, loss=1.0, perplexity=2.7)
                                    # Baseline: 1.0; Candidate evaluation: 0.80 (below 0.99 retention)
                                    mock_eval.side_effect = [
                                        EvaluationResult(total=10, correct=10, accuracy=1.0),
                                        EvaluationResult(total=10, correct=8, accuracy=0.80),
                                        EvaluationResult(total=10, correct=8, accuracy=0.80),
                                    ]

                                    summary = optimizer.optimize()

                                    assert mock_restore.called
                                    assert "minimum_step" in summary["stopping_reason"] or summary["stopping_reason"] == "max_evaluations_reached"
                                    # Verify rejection was logged
                                    records = optimizer.tracker.get_all_records()
                                    rejections = [r for r in records if r["status"] == "rejected_retention"]
                                    assert len(rejections) > 0


def test_nonfinite_candidate_is_rejected_before_acceptance(tmp_path):
    cfg = FLAPConfig(
        model=ModelConfig(model_id="test_model", device="cpu"),
        pruning=PruningConfig(max_candidate_evaluations=1),
        output_dir=str(tmp_path),
    )
    optimizer = FLAPOptimizer(cfg)
    optimizer.model = MagicMock()
    optimizer.model.return_value.loss.item.side_effect = [1.0, 5.0, 2.0, float("nan")]
    optimizer.tokenizer = MagicMock(return_value={"input_ids": torch.tensor([[1, 2]])})
    samples = [DatasetSample(id=str(i), question="q", gold_answer="a") for i in range(2)]
    optimizer.splits = {"calibration": [], "screening": samples, "acceptance": samples}
    optimizer.adapter = MagicMock()
    optimizer.adapter.count_parameters.return_value = 100
    optimizer.baseline_params = 100
    optimizer.importance_scores = {0: torch.ones(10)}
    with patch.object(optimizer, "initialize"), patch.object(optimizer, "run_profiling"), \
         patch("prunequest.flap.pruning.slicer.MLPSlicer.apply_plan"), \
         patch("prunequest.flap.pruning.manager.PruningStateManager.backup_mlp_weights"), \
         patch("prunequest.flap.pruning.manager.PruningStateManager.restore_mlp_weights") as restore, \
         patch("prunequest.flap.evaluation.gsm8k.GSM8KEvaluator.evaluate") as evaluate:
        evaluate.return_value = EvaluationResult(total=2, correct=2, accuracy=1.0)
        optimizer.optimize(resume=False)

    assert evaluate.call_count == 1  # baseline only
    restore.assert_called_once()
    rejection = next(r for r in optimizer.tracker.get_all_records() if r["status"] == "rejected_screening")
    assert "1/2 valid samples" in rejection["rejection_reason"]
    assert rejection["screening_loss"] is None
    assert rejection["screening_ppl"] is None
    records = (tmp_path / "history.jsonl").read_text(encoding="utf-8").splitlines()
    for record in records:
        json.loads(record, parse_constant=lambda value: pytest.fail(f"non-standard JSON number: {value}"))


def test_nonfinite_baseline_aborts_before_acceptance(tmp_path):
    cfg = FLAPConfig(model=ModelConfig(model_id="test_model", device="cpu"), output_dir=str(tmp_path))
    optimizer = FLAPOptimizer(cfg)
    optimizer.model = MagicMock()
    optimizer.model.return_value.loss.item.side_effect = [1.0, float("nan")]
    optimizer.tokenizer = MagicMock(return_value={"input_ids": torch.tensor([[1, 2]])})
    optimizer.splits = {"screening": [DatasetSample(id=str(i), question="q", gold_answer="a") for i in range(2)]}
    with patch("prunequest.flap.evaluation.gsm8k.GSM8KEvaluator.evaluate") as evaluate:
        with pytest.raises(ValueError, match="1/2 valid samples"):
            optimizer.establish_baseline()
    evaluate.assert_not_called()


@pytest.mark.parametrize("loss", [None, float("nan"), float("inf")])
def test_invalid_stored_baseline_cannot_be_resumed(tmp_path, loss):
    cfg = FLAPConfig(model=ModelConfig(model_id="test_model", device="cpu"), output_dir=str(tmp_path))
    optimizer = FLAPOptimizer(cfg)
    with patch.object(optimizer.tracker, "get_baseline", return_value={"accuracy": 1.0, "screening_loss": loss}):
        with pytest.raises(ValueError, match="Stored baseline"):
            optimizer.establish_baseline()


def test_zero_stored_baseline_can_be_resumed(tmp_path):
    cfg = FLAPConfig(model=ModelConfig(model_id="test_model", device="cpu"), output_dir=str(tmp_path))
    optimizer = FLAPOptimizer(cfg)
    baseline = {"accuracy": 1.0, "screening_loss": 0.0, "params_after": 100}
    with patch.object(optimizer.tracker, "get_baseline", return_value=baseline):
        assert optimizer.establish_baseline() == baseline
    assert optimizer.baseline_loss == 0.0
