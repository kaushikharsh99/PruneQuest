"""Offline SVD tests with randomly initialized decoder models."""

import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import AutoConfig, AutoModelForCausalLM, PreTrainedTokenizerFast

from prunequest.export.checkpoint import CheckpointExporter
from prunequest.export.validation import SubprocessValidator
from prunequest.pruning.svd import factorize, rank_plan, svd_trial


def tiny(family="llama", layers=1):
    torch.manual_seed(8)
    config = AutoConfig.for_model(
        family,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=32,
        max_position_embeddings=64,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        tie_word_embeddings=False,
    )
    return AutoModelForCausalLM.from_config(config).eval()


def tokenizer():
    raw = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1}, unk_token="[UNK]"))
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="[UNK]")
    tok.add_tokens(["hello"])
    return tok


@pytest.mark.parametrize("family", ["llama", "qwen2", "mistral"])
def test_roundtrip(family, tmp_path):
    model = tiny(family)
    batch = {"input_ids": torch.arange(1, 25)[None, :]}
    original = dict(model.named_modules())
    baseline = model(**batch).logits.detach()
    with svd_trial(model, [batch], 0.25) as result:
        ranks = model.config.prunequest_svd
        assert len(ranks) == 7
        weights = sum(original[path].weight.numel() for path in ranks)
        assert result.params_removed >= weights * 0.25
        assert result.params_after == sum(p.numel() for p in model.parameters())
        path = CheckpointExporter.export_model(model, tokenizer(), str(tmp_path), family)
        loaded = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
        torch.testing.assert_close(loaded(**batch).logits, model(**batch).logits)
    assert original == dict(model.named_modules())
    assert not hasattr(model.config, "prunequest_svd")
    torch.testing.assert_close(model(**batch).logits, baseline)
    ok, message = SubprocessValidator.validate_checkpoint(path, prompt="hello", max_new_tokens=1)
    assert ok, message


@pytest.mark.parametrize("rank", [1, 3, 5])
def test_weighted_error(rank):
    torch.manual_seed(4)
    x = torch.randn(32, 9, dtype=torch.double) * torch.arange(1, 10)
    source = torch.nn.Linear(9, 7, dtype=x.dtype)
    result = factorize(source, x.T @ x, rank, damping=0)
    tail = torch.linalg.svdvals(x @ source.weight.T)[rank:]
    torch.testing.assert_close((source(x) - result(x)).square().sum(), tail.square().sum())
    assert sum(p.numel() for p in result.parameters()) == rank * 16 + 7


@pytest.mark.parametrize("ratio", [-1, 0, 0.999, 1, float("nan")])
def test_invalid_budget(ratio):
    with pytest.raises(ValueError):
        rank_plan(tiny(), ratio)


def test_midway_failure(monkeypatch):
    model = tiny()
    original = dict(model.named_modules())

    def fail_second(*args):
        if original != dict(model.named_modules()):
            raise RuntimeError("interrupted")
        return factorize(*args)

    monkeypatch.setattr("prunequest.pruning.svd.factorize", fail_second)
    with (
        pytest.raises(RuntimeError, match="interrupted"),
        svd_trial(model, [{"input_ids": torch.arange(1, 25)[None, :]}], 0.25),
    ):
        pytest.fail("unexpected candidate")
    assert original == dict(model.named_modules())
    assert all(not layer._forward_pre_hooks for layer in model.modules())


@pytest.mark.parametrize(
    "only,loss,accuracy,valid,status",
    [
        (True, 1.0, 1.0, True, "accepted"),
        (False, 1.0, 1.0, True, "accepted"),
        (True, float("nan"), 1.0, True, "rejected_screen"),
        (True, 1.0, 0.0, True, "rejected_retention"),
        (True, 1.0, 1.0, False, "rejected_reload"),
    ],
)
def test_search(tmp_path, monkeypatch, only, loss, accuracy, valid, status):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from prunequest.sweep.config import JointSweepConfig
    from prunequest.sweep.optimizer import JointIncrementalOptimizer, ProxyScreeningEvaluator, CheckpointValidator

    cfg = JointSweepConfig(output_dir=str(tmp_path))
    cfg.pruning.svd_only = only
    cfg.pruning.svd_ratio = 0.25
    cfg.model.device = "cpu"
    opt = JointIncrementalOptimizer(cfg)
    opt.model = tiny()
    original = dict(opt.model.named_modules())
    opt.tokenizer = tokenizer()
    opt.baseline_params = sum(p.numel() for p in opt.model.parameters())
    opt.baseline_accuracy = opt.baseline_loss = 1.0
    opt.calibration_samples = [SimpleNamespace(question="hello")]
    opt._propose_candidates = Mock(return_value={})
    opt._evaluate_benchmark = Mock(return_value=SimpleNamespace(accuracy=accuracy))
    monkeypatch.setattr(ProxyScreeningEvaluator, "evaluate_loss", Mock(return_value=SimpleNamespace(loss=loss)))
    monkeypatch.setattr(CheckpointValidator, "validate", Mock(return_value=(valid, "check")))
    if not only:
        opt.total_blocks_removed = 2
        opt.total_flap_ratio_applied = 0.125
    opt.optimize(resume=False)
    assert opt._propose_candidates.called == (not only)
    assert opt.tracker.records[-1]["status"] == status
    assert original == dict(opt.model.named_modules())
    if status == "accepted":
        resumed = JointIncrementalOptimizer(cfg)
        resumed.model = tiny()
        resumed.baseline_loss = 1.0
        summary = resumed.optimize(resume=True)
        assert summary["stopping_reason"] == "terminal_svd_checkpoint"
        assert summary["total_blocks_removed"] == (0 if only else 2)
        assert summary["total_flap_ratio_applied"] == (0 if only else 0.125)
        # Legacy exports only carry model geometry.
        next((tmp_path / "checkpoints").glob("*/joint_state.json")).unlink()
        resumed.model.config.num_hidden_layers = 3
        resumed.model.config.intermediate_size = 64
        legacy = resumed.optimize(resume=True)
        assert legacy["total_blocks_removed"] == 2
        assert legacy["total_flap_ratio_applied"] == 0.5
    if status == "rejected_reload":
        assert not list((tmp_path / "checkpoints").iterdir())
        assert not opt.tracker.records[-1]["checkpoint_path"]
        previous = tmp_path / "checkpoints" / "iter_1_svd"
        previous.mkdir()
        marker = previous / "saved"
        marker.touch()
        with pytest.raises(FileExistsError):
            opt._run_svd_trial(1, "baseline")
        assert marker.exists()


def test_svd_after_structural_pruning(tmp_path):
    from prunequest.flap.allocation import PruningAllocator
    from prunequest.sweep.state import JointStateManager

    model = tiny(layers=2)
    JointStateManager.remove_block(model, 0)
    plan = PruningAllocator.allocate_uniform({0: torch.arange(32)}, 0.25)
    JointStateManager.slice_mlp_channels(model, plan)
    parent = dict(model.named_modules())
    batch = {"input_ids": torch.arange(1, 25)[None, :]}
    with svd_trial(model, [batch], 0.25):
        path = CheckpointExporter.export_model(model, tokenizer(), str(tmp_path), "mixed")
        loaded = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=True)
        assert loaded.config.intermediate_size == 24
        assert loaded.config.num_hidden_layers == 1
        torch.testing.assert_close(loaded(**batch).logits, model(**batch).logits)
    assert parent == dict(model.named_modules())


def test_api_preserves_config(monkeypatch):
    from unittest.mock import Mock
    from prunequest.api import run_svd
    from prunequest.sweep.config import JointSweepConfig

    cfg = JointSweepConfig()
    factory = Mock()
    monkeypatch.setattr("prunequest.sweep.optimizer.JointIncrementalOptimizer", factory)
    run_svd(cfg, ratio=0.25)
    resolved = factory.call_args.args[0]
    assert resolved.pruning.svd_only and resolved.pruning.svd_ratio == 0.25
    assert cfg.pruning.svd_ratio is None
    factory.return_value.optimize.assert_called_once_with(resume=False)


@pytest.mark.parametrize("only", [True, False])
def test_cli_svd_options(monkeypatch, tmp_path, only):
    from unittest.mock import Mock
    from typer.testing import CliRunner
    from prunequest.cli import app
    from prunequest.sweep.config import JointSweepConfig

    factory = Mock()
    factory.return_value.run_baseline.return_value = {"accuracy": 1, "screening_loss": 1, "params_before": 500}
    factory.return_value.optimize.return_value = {}
    monkeypatch.setattr("prunequest.sweep.optimizer.JointIncrementalOptimizer", factory)
    args = ["full-sweep", "--output", str(tmp_path), "--svd-ratio", "0.25"]
    if only:
        args.append("--svd-only")
    result = CliRunner().invoke(app, args)
    assert result.exit_code == 0, (result.output, result.exception)
    resolved = JointSweepConfig.from_yaml(str(tmp_path / "resolved_config.yaml"))
    assert resolved.pruning.svd_only == only
    assert resolved.pruning.svd_ratio == 0.25


def test_failed_calibration_removes_hooks_and_restores_modes():
    model = tiny().train()
    model.model.layers[0].mlp.eval()
    modes = {layer: layer.training for layer in model.modules()}
    batch = {"input_ids": torch.tensor([[1, 0]]), "attention_mask": torch.tensor([[1, 0]])}
    with pytest.raises(ValueError, match="unpadded"), svd_trial(model, [batch], 0.25):
        pytest.fail("unexpected candidate")
    assert modes == {layer: layer.training for layer in model.modules()}
    assert all(not layer._forward_pre_hooks for layer in model.modules())
