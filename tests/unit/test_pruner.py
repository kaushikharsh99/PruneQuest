"""
Unit tests for LayerPruner using synthetic model adapter.
"""

import pytest
from transformers.models.qwen2.configuration_qwen2 import Qwen2Config
from transformers.models.qwen2.modeling_qwen2 import Qwen2ForCausalLM

from prunequest.models.qwen2 import Qwen2Adapter
from prunequest.pruning.layers import LayerPruner


@pytest.fixture
def synthetic_adapter():
    cfg = Qwen2Config(
        vocab_size=500,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    model = Qwen2ForCausalLM(cfg)
    adapter = Qwen2Adapter("dummy", device="cpu")
    adapter.model = model
    return adapter


def test_layer_pruner_analysis_and_candidates(synthetic_adapter):
    pruner = LayerPruner()
    analysis = pruner.analyze(synthetic_adapter)
    assert "layer_rankings" in analysis
    assert len(analysis["layer_rankings"]) == 4

    cands = pruner.propose_candidates(synthetic_adapter, analysis, top_k=2)
    assert len(cands) == 2
    assert cands[0].pruning_type == "layer"
    assert "layer_idx" in cands[0].target_info


def test_layer_pruner_apply(synthetic_adapter):
    pruner = LayerPruner()
    analysis = pruner.analyze(synthetic_adapter)
    cands = pruner.propose_candidates(synthetic_adapter, analysis, top_k=1)

    result = pruner.apply_pruning(synthetic_adapter, cands[0])
    assert result.validation_passed is True
    assert result.params_removed > 0
    assert len(synthetic_adapter.get_layers()) == 3


def test_layer_pruner_forwards_angular_metric(synthetic_adapter):
    from types import SimpleNamespace
    from unittest.mock import MagicMock, patch

    synthetic_adapter.tokenizer = MagicMock()
    samples = [SimpleNamespace(question="What is 2+2?")]
    pruner = LayerPruner(metric="angular")

    with patch("prunequest.pruning.layers.compute_block_influence", return_value=[]) as mock_bi:
        pruner.analyze(synthetic_adapter, calibration_samples=samples, max_samples=8)

    mock_bi.assert_called_once()
    assert mock_bi.call_args.kwargs["metric"] == "angular"


@pytest.mark.parametrize("container_kind", ["top_layers", "transformer_h"])
def test_compute_block_influence_supports_alt_layer_containers(container_kind):
    from types import SimpleNamespace
    from unittest.mock import MagicMock
    import torch
    import torch.nn as nn
    from prunequest.pruning.importance import compute_block_influence

    class AltModel(nn.Module):
        def __init__(self):
            super().__init__()
            if container_kind == "top_layers":
                self.layers = nn.ModuleList([nn.Linear(4, 4) for _ in range(3)])
            else:
                self.transformer = SimpleNamespace(h=nn.ModuleList([nn.Linear(4, 4) for _ in range(3)]))

        def forward(self, input_ids=None, output_hidden_states=False, **kwargs):
            h0 = torch.ones(1, 2, 4)
            h1 = torch.ones(1, 2, 4)
            h2 = torch.tensor([[[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]])
            h3 = torch.tensor([[[0.0, 1.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]])
            return SimpleNamespace(hidden_states=[h0, h1, h2, h3])

    class Batch(dict):
        def to(self, device):
            return self

    tokenizer = MagicMock(return_value=Batch(input_ids=torch.tensor([[1, 2]])))
    samples = [SimpleNamespace(question="hello")]

    scores = compute_block_influence(
        model=AltModel(),
        tokenizer=tokenizer,
        calibration_samples=samples,
        metric="angular",
        device="cpu",
    )

    assert len(scores) == 3
    assert scores[0]["layer_idx"] == 0
    assert scores[0]["score"] == pytest.approx(0.0, abs=1e-4)
