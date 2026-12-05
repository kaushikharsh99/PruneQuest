"""Count causal language model parameters without allocating weight storage."""

import torch
from transformers import AutoConfig, AutoModelForCausalLM


# The strategy resolver accepts these aliases for the same Transformers architectures.
_MODEL_TYPE_ALIASES = {"qwen2.5": "qwen2", "llama2": "llama", "llama3": "llama"}


def count_model_parameters(model_type: str, raw_config: dict) -> int:
    """Count unique parameters in the built-in architecture described by the config."""
    config_options = {key: value for key, value in raw_config.items() if key != "model_type"}
    config = AutoConfig.for_model(_MODEL_TYPE_ALIASES.get(model_type, model_type), **config_options)
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(config, trust_remote_code=False)
        model.tie_weights()
    return sum(parameter.numel() for parameter in model.parameters())
