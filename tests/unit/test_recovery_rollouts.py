"""Deterministic sampling and completion scoring on tiny CPU models."""

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from prunequest.benchmarks.base import BenchmarkSample
from prunequest.recovery.rollouts import completion_logps, sample_rollouts


class Tokenizer:
    eos_token_id = 0
    pad_token_id = 0

    def encode(self, prompt):
        return [int(word) for word in prompt.split()]

    def decode(self, ids, skip_special_tokens):
        assert skip_special_tokens
        return " ".join(str(token) for token in ids if token != 0)


class ScriptedModel(torch.nn.Module):
    """First row stops immediately, second generates one token, last two hit the cap."""

    def forward(self, input_ids, **kwargs):
        logits = torch.full((*input_ids.shape, 8), -100.0)
        for row, token in enumerate([0, 4 if input_ids.shape[1] == 2 else 0, 5, 6]):
            if row < len(input_ids):
                logits[row, -1, token] = 0
        return SimpleNamespace(logits=logits)


def render(tokenizer, sample):
    assert sample.gold_answer == ""
    return sample.question


def sample(model, **overrides):
    kwargs = dict(
        samples=[BenchmarkSample("x", "1", "4"), BenchmarkSample("y", "2 3", "5 5")],
        format_prompt=render, verify=lambda answer, gold: float(answer == gold),
        num_generations=2, max_new_tokens=2, max_length=4, seed=17, device="cpu",
    )
    kwargs.update(overrides)
    return sample_rollouts(model, Tokenizer(), **kwargs)


def test_variable_prompts_eos_and_truncation():
    answers = []

    def grade(answer, gold):
        answers.append((answer, gold))
        return float(answer == gold)

    batch = sample(ScriptedModel(), verify=grade)
    assert answers == [("", "4"), ("4", "4"), ("5 5", "5 5"), ("6 6", "5 5")]
    assert batch.rewards.tolist() == [[0, 1], [1, 0]]
    assert batch.input_ids.tolist() == [[0, 1, 0, 0], [0, 1, 4, 0], [2, 3, 5, 5], [2, 3, 6, 6]]
    assert batch.attention_mask.tolist() == [[0, 1, 1, 0], [0, 1, 1, 1], [1] * 4, [1] * 4]
    assert batch.completion_mask.tolist() == [[1, 0], [1, 1], [1, 1], [1, 1]]
    assert batch.old_logps[0, 1] == 0


@pytest.mark.parametrize("singleton", [False, True])
def test_rescoring_matches_seeded_sampling_with_gradients(singleton):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(1)
        model = LlamaForCausalLM(LlamaConfig(
            vocab_size=8, hidden_size=8, intermediate_size=16, num_hidden_layers=1,
            num_attention_heads=2, num_key_value_heads=2, attention_dropout=0.5,
            eos_token_id=0, pad_token_id=0,
        ))
    model.train()
    options = {"samples": [BenchmarkSample("x", "1", "4")], "num_generations": 1} if singleton else {}
    rng = torch.get_rng_state()
    batch = sample(model, **options)
    repeat = sample(model, **options)
    assert torch.equal(torch.get_rng_state(), rng)
    assert torch.equal(batch.input_ids, repeat.input_ids)
    assert not batch.old_logps.requires_grad
    current = completion_logps(model, batch)
    assert model.training
    torch.testing.assert_close(current, batch.old_logps)
    torch.testing.assert_close(current.sum(-1), batch.old_logps.sum(-1))
    (-current.sum()).backward()
    assert model.lm_head.weight.grad.abs().sum() > 0


def test_stop_at_first_eos_and_reject_empty_completion_mask():
    model = ScriptedModel()
    batch = sample(model, samples=[BenchmarkSample("x", "1", "4")], num_generations=1)
    assert batch.completion_mask.tolist() == [[True]]
    batch.completion_mask.zero_()
    with pytest.raises(ValueError, match="completion token"):
        completion_logps(model, batch)


@pytest.mark.parametrize("options,match", [
    ({"samples": []}, "positive"),
    ({"max_new_tokens": 0}, "positive"),
    ({"max_length": 3}, "max_length"),
    ({"samples": [BenchmarkSample("x", "", "4")]}, "empty prompt"),
    ({"verify": lambda *_: float("nan")}, "non-finite reward"),
])
def test_invalid_inputs(options, match):
    with pytest.raises(ValueError, match=match):
        sample(ScriptedModel(), **options)
