"""Tests for Issue #113: post-pruning LoRA and logit distillation recovery."""

from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from prunequest.config import PruneQuestConfig
from prunequest.recovery import RecoveryConfig, RecoveryTrainer
from prunequest.recovery.trainer import PEFT_AVAILABLE


class _TinyTokenizer:
    pad_token = "<pad>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1

    def __call__(self, texts, return_tensors="pt", padding=True, truncation=True, max_length=32):
        batch = [texts] if isinstance(texts, str) else list(texts)
        input_ids = torch.randint(0, 32, (len(batch), 6), dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        return SimpleNamespace(
            input_ids=input_ids,
            attention_mask=attention_mask,
            to=lambda dev: {"input_ids": input_ids, "attention_mask": attention_mask},
        )


def _tiny_llama():
    cfg = LlamaConfig(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
    )
    return LlamaForCausalLM(cfg)


def test_lora_recovery_and_merge():
    model = _tiny_llama()
    tok = _TinyTokenizer()
    cfg = RecoveryConfig(enabled=True, method="lora", max_steps=2, lora_r=2, lora_alpha=4)
    samples = [{"question": "2+2?", "gold_answer": "4"}]

    res = RecoveryTrainer.recover(model, tok, samples, cfg, device="cpu")
    assert res.steps_completed == 2
    assert res.merged is PEFT_AVAILABLE
    assert isinstance(res.model, LlamaForCausalLM)
    assert res.initial_loss > 0.0
    assert res.final_loss > 0.0


def test_distillation_recovery_with_teacher():
    student = _tiny_llama()
    teacher = _tiny_llama()
    tok = _TinyTokenizer()
    cfg = RecoveryConfig(enabled=True, method="distillation", max_steps=2, lora_r=2, lora_alpha=4)
    samples = ["hello world"]

    res = RecoveryTrainer.recover(student, tok, samples, cfg, teacher_model=teacher, device="cpu")
    assert res.method == "distillation"
    assert res.steps_completed == 2
    assert res.merged is PEFT_AVAILABLE


def test_config_includes_recovery():
    cfg = PruneQuestConfig()
    assert cfg.recovery.enabled is False
    assert cfg.recovery.method == "lora"
