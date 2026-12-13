"""Tests for Issue #112: GQA-aware attention head and KV-group structured pruning."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from prunequest.flap.pruning.attention_slicer import AttentionHeadScorer, AttentionHeadSlicer
from prunequest.models.discovery import ModelInspector
from prunequest.sweep.state import JointStateManager


class _DummyGQA(nn.Module):
    def __init__(self, hidden_size=32, num_heads=8, num_kv_heads=2, head_dim=4):
        super().__init__()
        self.num_heads = num_heads
        self.num_key_value_heads = num_kv_heads
        self.num_key_value_groups = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)


class _DummyMLP(nn.Module):
    def __init__(self, hidden_size=32, intermediate_size=64):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)


class _DummyLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = _DummyGQA()
        self.mlp = _DummyMLP()


class _DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_DummyLayer(), _DummyLayer()])
        self.config = SimpleNamespace(
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=8,
            num_key_value_heads=2,
        )


def test_gqa_head_scoring_slicing_and_rollback():
    model = _DummyModel()
    orig_params = sum(p.numel() for p in model.parameters())

    backup = JointStateManager.backup_state(model)
    scores = AttentionHeadScorer.score_kv_groups(model)
    assert set(scores.keys()) == {0, 1}
    assert scores[0].shape == (2,)

    plan = AttentionHeadScorer.allocate_uniform(scores, model, prune_ratio=0.5)
    assert len(plan.keep_kv_heads[0]) == 1
    assert len(plan.keep_q_heads[0]) == 4

    res = AttentionHeadSlicer.apply_plan(model, plan)
    assert res["total_params_removed"] > 0
    assert model.config.num_attention_heads == 4
    assert model.config.num_key_value_heads == 1
    assert model.layers[0].self_attn.q_proj.out_features == 16
    assert model.layers[0].self_attn.k_proj.out_features == 4
    assert model.layers[0].self_attn.o_proj.in_features == 16

    # Forward projection check on sliced attention
    x = torch.randn(1, 3, 32)
    q = model.layers[0].self_attn.q_proj(x)
    out = model.layers[0].self_attn.o_proj(q)
    assert out.shape == (1, 3, 32)

    JointStateManager.restore_state(model, backup)
    assert sum(p.numel() for p in model.parameters()) == orig_params
    assert model.config.num_attention_heads == 8
    assert model.config.num_key_value_heads == 2


def test_model_inspector_reports_attention_pruning_capability():
    cfg = MagicMock()
    cfg.model_type = "qwen2"
    cfg.architectures = ["Qwen2ForCausalLM"]
    cfg.num_hidden_layers = 24
    cfg.hidden_size = 1536
    cfg.intermediate_size = 8960
    cfg.num_attention_heads = 12
    cfg.num_key_value_heads = 2
    cfg.vocab_size = 151936
    cfg.is_encoder_decoder = False
    cfg.quantization_config = None
    cfg.num_local_experts = None
    cfg.vision_config = None

    with patch("transformers.AutoConfig.from_pretrained", return_value=cfg):
        report = ModelInspector.inspect("Qwen/Qwen2.5-1.5B")
    assert "attention_head_pruning" in report.supported_operations
    assert "mlp_width_pruning" in report.supported_operations
