"""Offline preference recovery, including the CLI through merged checkpoint reload."""

import json
import math
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from transformers import AutoModelForCausalLM, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast
from typer.testing import CliRunner

from prunequest.benchmarks.base import BenchmarkSample
from prunequest.benchmarks.spec import BenchmarkSpec, NativeBenchmark
from prunequest.cli import app
from prunequest.orchestrator.optimizer import UnifiedOptimizer
from prunequest.recovery import RecoveryConfig, RecoveryTrainer, standalone
from prunequest.recovery.preferences import PreferenceTask, dpo_loss, sampled_kl, train_preferences
from prunequest.recovery.verifiers import build_verifier


def test_dpo_step_increases_chosen_margin_and_masks_padding():
    policy = torch.nn.Parameter(torch.tensor([[-2., -1.], [-2., -9.], [-1., -1.], [-2., -2.]]))
    reference = policy.detach().clone().requires_grad_()
    rewards = torch.tensor([[0., 1.], [1., 1.]])
    mask = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 1]], dtype=torch.bool)
    optimizer = torch.optim.SGD([policy], lr=0.1)
    loss, margin = dpo_loss(policy, reference, rewards, mask, beta=0.5)
    assert loss.item() == pytest.approx(math.log(2))
    assert margin.item() == 0
    loss.backward()
    assert reference.grad is None
    assert policy.grad[1, 1] == 0 and policy.grad[2:].count_nonzero() == 0
    assert policy.grad[0].tolist() == [0.25, 0.25]
    optimizer.step()
    assert dpo_loss(policy, reference, rewards, mask, beta=0.5)[1] > 0


def test_dpo_pairs_never_cross_prompts_and_ties_are_deterministic():
    policy = torch.tensor([[-1.], [-5.], [-2.], [-4.], [-2.], [-3.]])
    rewards = torch.tensor([[1., 1., 0.], [0., 1., 0.]])
    mask = torch.ones_like(policy, dtype=torch.bool)
    _, margin = dpo_loss(policy, torch.zeros_like(policy), rewards, mask, beta=1.)
    assert margin.item() == 1.5
    with pytest.raises(ValueError, match="strict preference"):
        dpo_loss(policy, policy, torch.ones_like(rewards), mask, beta=1.)


def test_sampled_kl_ignores_padding():
    policy = torch.tensor([[-1., -2., -1000.]])
    reference = torch.tensor([[-1., -1., 0.]])
    mask = torch.tensor([[True, True, False]])
    kl = sampled_kl(policy, reference, mask)
    torch.testing.assert_close(kl, torch.tensor([[0., math.e - 2., 0.]]))


class TinyPolicy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.scores = torch.nn.Parameter(torch.zeros(4))

    def forward(self, input_ids, **kwargs):
        return SimpleNamespace(logits=self.scores.expand(*input_ids.shape, -1))


def tiny_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace

    backend = Tokenizer(WordLevel({"<pad>": 0, "<unk>": 1, "prompt": 2, "yes": 3}, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, pad_token="<pad>", unk_token="<unk>")


def native():
    return NativeBenchmark(BenchmarkSpec(name="tiny", dataset={"path": "unused"}))


def train(policy, reference, samples, method="dpo"):
    benchmark = native()
    config = RecoveryConfig(method=method, max_steps=2, num_generations=32, max_new_tokens=1)
    return train_preferences(
        policy, reference, tiny_tokenizer(), samples,
        PreferenceTask(benchmark.format_prompt, build_verifier(benchmark)),
        config, torch.optim.SGD(policy.parameters(), lr=0.2), "cpu",
    )


@pytest.mark.parametrize("method", ["dpo", "grpo"])
def test_online_update_skips_ties_and_freezes_reference(method):
    policy = TinyPolicy()
    reference = deepcopy(policy)
    samples = [BenchmarkSample("one", "prompt", "unreachable"), BenchmarkSample("two", "prompt", "yes")]
    losses, history = train(policy, reference, samples, method)
    assert len(losses) == 1
    assert history[0]["updates"] == 0 and history[0]["skipped_groups"] == 1
    assert history[1]["updates"] == 1 and history[1]["valid_groups"] == 1
    assert history[1]["sampled_kl"] == 0
    assert all(math.isfinite(x) for step in history for x in step.values())
    assert policy.scores[3] > 0
    assert reference.scores.grad is None and reference.scores.count_nonzero() == 0


def test_grpo_resamples_from_updated_student_with_reference_fixed():
    policy = TinyPolicy()
    reference = deepcopy(policy)
    losses, history = train(policy, reference, [BenchmarkSample("one", "prompt", "yes")], "grpo")
    assert len(losses) == 2
    assert history[0]["sampled_kl"] == 0.0
    assert history[1]["sampled_kl"] > 0.0
    # A stale sampling policy would no longer match the student on the second attempt.
    assert history[1]["ratio_mean"] == pytest.approx(1.0)
    assert reference.scores.count_nonzero() == 0


@pytest.mark.parametrize("method", ["dpo", "grpo"])
def test_nonfinite_gradients_abort_before_optimizer_step(method):
    policy = TinyPolicy()
    policy.scores.register_hook(lambda grad: torch.full_like(grad, float("inf")))
    with pytest.raises(RuntimeError, match="non-finite"):
        train(policy, deepcopy(policy), [BenchmarkSample("one", "prompt", "yes")], method)
    assert policy.scores.count_nonzero() == 0


@pytest.mark.parametrize("method", ["dpo", "grpo"])
def test_all_ties_have_a_finite_attempt_budget(method):
    policy = TinyPolicy()
    with pytest.raises(ValueError, match="after 2 attempts"):
        train(policy, deepcopy(policy), [BenchmarkSample("one", "prompt", "unreachable")], method)
    assert policy.scores.count_nonzero() == 0


@pytest.mark.parametrize("method", ["dpo", "grpo"])
def test_nonfinite_metrics_abort_before_update(method):
    policy = TinyPolicy()
    reference = deepcopy(policy)
    reference.scores.data[0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        train(policy, reference, [BenchmarkSample("one", "prompt", "yes")], method)
    assert policy.scores.count_nonzero() == 0


@pytest.mark.parametrize("option", [{"beta": 0}, {"beta": float("inf")}, {"num_generations": 1}, {"max_new_tokens": 0}])
def test_invalid_preference_config(option):
    with pytest.raises(ValueError):
        RecoveryConfig(method="dpo", **option)


def test_preferences_are_standalone_only():
    with pytest.raises(ValueError, match="standalone"):
        UnifiedOptimizer.optimize(model="unused", recover=True, recover_method="dpo")


def test_no_full_finetuning_fallback(monkeypatch):
    monkeypatch.setattr(standalone.trainer, "PEFT_AVAILABLE", False)
    with pytest.raises(ValueError, match="PEFT"):
        RecoveryTrainer.recover(
            TinyPolicy(), tiny_tokenizer(), [BenchmarkSample("one", "prompt", "yes")],
            RecoveryConfig(method="dpo"), teacher_model=TinyPolicy(),
            preference_task=PreferenceTask(native().format_prompt, build_verifier(native())),
        )


@pytest.mark.parametrize("method", ["dpo", "grpo"])
def test_preference_guards_run_before_weight_loading(tmp_path, monkeypatch, method):
    checkpoint = tmp_path / "student"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text("{}")
    loader = Mock()
    monkeypatch.setattr(standalone, "_load_model", loader)
    monkeypatch.setattr(standalone.trainer, "PEFT_AVAILABLE", True)
    benchmark = native()
    benchmark.load_data = lambda: {
        "calibration": [BenchmarkSample("one", "prompt", "yes")],
        "test": [BenchmarkSample("other", " PROMPT ", "different")],
    }
    monkeypatch.setattr(standalone.BenchmarkRegistry, "get_benchmark", lambda *a, **kw: benchmark)
    args = (str(checkpoint), str(tmp_path / "output"), RecoveryConfig(method=method))
    with pytest.raises(ValueError, match="--teacher"):
        standalone.recover_checkpoint(*args, benchmark="tiny")
    with pytest.raises(ValueError, match="separate unpruned"):
        standalone.recover_checkpoint(*args, benchmark="tiny", teacher=str(checkpoint))
    with pytest.raises(ValueError, match="native --benchmark"):
        standalone.recover_checkpoint(*args, dataset="train.jsonl", teacher="ref")
    with pytest.raises(ValueError, match="test split overlap"):
        standalone.recover_checkpoint(*args, benchmark="tiny", teacher="ref", device="cpu")
    loader.assert_not_called()


@pytest.mark.parametrize("method", ["dpo", "grpo"])
def test_preference_cli_merges_and_reloads_one_update(tmp_path, monkeypatch, method):
    pytest.importorskip("peft")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        reference = LlamaForCausalLM(LlamaConfig(
            vocab_size=4, hidden_size=8, intermediate_size=16,
            num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2,
            eos_token_id=0, pad_token_id=0,
        ))
    student = deepcopy(reference)
    student.model.layers = torch.nn.ModuleList([student.model.layers[0]])
    student.config.num_hidden_layers = 1
    for name, model in (("student", student), ("original", reference)):
        model.save_pretrained(tmp_path / name)
        tiny_tokenizer().save_pretrained(tmp_path / name)
    benchmark = native()
    benchmark.load_data = lambda: {
        "calibration": [BenchmarkSample("one", "prompt", "yes")],
        "dev": [BenchmarkSample("two", "other", "no")],
    }
    monkeypatch.setattr(standalone.BenchmarkRegistry, "get_benchmark", lambda *a, **kw: benchmark)
    out = tmp_path / "recovered"
    result = CliRunner().invoke(app, [
        "recover", "--checkpoint", str(tmp_path / "student"), "--output", str(out),
        "--method", method, "--teacher", str(tmp_path / "original"), "--benchmark", "tiny",
        "--steps", "1", "--device", "cpu", "--seed", "2", "--num-generations", "32",
        "--max-new-tokens", "2", "--beta", "0.2", "--lora-r", "2",
    ])
    assert result.exit_code == 0, (result.output, result.exception)
    recovered = AutoModelForCausalLM.from_pretrained(out, local_files_only=True)
    assert recovered.config.num_hidden_layers == 1
    assert torch.isfinite(recovered(input_ids=torch.tensor([[2]])).logits).all()
    assert recovered.state_dict().keys() == student.state_dict().keys()
    assert any(not torch.equal(v, recovered.state_dict()[k]) for k, v in student.state_dict().items())
    summary = json.loads((out / "provenance.json").read_text())["recovery"]
    assert summary["method"] == method and summary["merged"]
    assert summary["steps_completed"] == summary["attempts"] == 1
    assert summary["verifier"] == "exact_match"
    assert summary["config"]["beta"] == 0.2
    assert summary["step_metrics"][0]["generated_tokens"] > 32
    assert all(math.isfinite(x) for x in summary["step_metrics"][0].values())
    if method == "grpo":
        assert summary["step_metrics"][0]["ratio_mean"] == pytest.approx(1.0, abs=1e-5)
        assert summary["step_metrics"][0]["advantage_std"] == pytest.approx(1.0)
