from unittest.mock import MagicMock
import math
import pytest
import torch
from prunequest.flap.calibration.dataset import DatasetSample
from prunequest.flap.evaluation.screening import ProxyScreeningEvaluator


def test_proxy_screening_evaluator():
    mock_model = MagicMock()
    mock_out = MagicMock()
    mock_out.loss.item.return_value = 1.5
    mock_model.return_value = mock_out

    mock_tokenizer = MagicMock()
    mock_tokenizer.return_value = {
        "input_ids": torch.tensor([[101, 102, 103]]),
        "attention_mask": torch.tensor([[1, 1, 1]]),
    }

    samples = [
        DatasetSample(id="s1", question="What is 2+2?", gold_answer="4"),
        DatasetSample(id="s2", question="What is 3*5?", gold_answer="15"),
    ]

    res = ProxyScreeningEvaluator.evaluate_loss(mock_model, mock_tokenizer, samples, device="cpu")
    assert res.total == 2
    assert res.valid_samples == 2
    assert res.loss == 1.5
    assert res.perplexity > 0.0


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_sample_cannot_improve_screening_loss(invalid):
    model = MagicMock()
    model.return_value.loss.item.side_effect = [2.0, invalid]
    tokenizer = MagicMock(return_value={"input_ids": torch.tensor([[1, 2]])})
    samples = [DatasetSample(id=str(i), question="q", gold_answer="a") for i in range(2)]

    result = ProxyScreeningEvaluator.evaluate_loss(model, tokenizer, samples, device="cpu")

    assert result.total == 2
    assert math.isinf(result.loss)
    assert result.valid_samples == 1


def test_empty_screening_set_is_invalid():
    result = ProxyScreeningEvaluator.evaluate_loss(MagicMock(), MagicMock(), [], device="cpu")
    assert result.valid_samples == 0
    assert math.isinf(result.loss)


def test_real_causal_lm_single_token_loss_is_rejected():
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=20, n_layer=1, n_head=1, n_embd=8, n_positions=16,
        bos_token_id=0, eos_token_id=1,
    ))
    tokenizer = MagicMock(side_effect=[
        {"input_ids": torch.tensor([[2, 3, 4]])},
        {"input_ids": torch.tensor([[2]])},
    ])
    samples = [DatasetSample(id=str(i), question="q", gold_answer="a") for i in range(2)]

    result = ProxyScreeningEvaluator.evaluate_loss(model, tokenizer, samples, device="cpu")

    assert result.valid_samples == 1
    assert math.isinf(result.loss)
