"""Validate metadata-only parameter counts against small local model instances."""

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM, CONFIG_MAPPING

from prunequest.orchestrator.model_size import count_model_parameters


@pytest.mark.parametrize(
    ("family", "architecture_args"),
    [
        ("qwen2", {"num_key_value_heads": 2}),
        ("llama", {"num_key_value_heads": 2, "attention_bias": True}),
        ("mistral", {"num_key_value_heads": 1}),
        ("gemma", {"num_key_value_heads": 2, "head_dim": 16}),
        ("gemma2", {"num_key_value_heads": 2, "head_dim": 16}),
        ("phi", {"num_key_value_heads": 4}),
        ("phi3", {"num_key_value_heads": 2}),
    ],
)
@pytest.mark.parametrize("tied", [False, True], ids=["untied", "tied"])
def test_count_model_parameters_matches_cpu_model(family, architecture_args, tied):
    if family not in CONFIG_MAPPING:
        pytest.skip(f"Installed Transformers version does not provide {family}")
    config = AutoConfig.for_model(
        family,
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        vocab_size=80,
        tie_word_embeddings=tied,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        **architecture_args,
    )

    with torch.device("cpu"):
        reference = AutoModelForCausalLM.from_config(config)
    assert (reference.get_input_embeddings().weight is reference.get_output_embeddings().weight) == tied
    expected = sum(parameter.numel() for parameter in reference.parameters())
    assert count_model_parameters(family, config.to_dict()) == expected


def test_count_model_parameters_uses_transformers_defaults():
    # Llama defaults to one key/value head per attention head without an override.
    raw_config = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_hidden_layers": 1,
        "vocab_size": 80,
    }
    config = AutoConfig.for_model("llama", **raw_config)
    assert config.num_key_value_heads == config.num_attention_heads
    with torch.device("cpu"):
        reference = AutoModelForCausalLM.from_config(config)
    assert count_model_parameters("llama", raw_config) == sum(parameter.numel() for parameter in reference.parameters())
