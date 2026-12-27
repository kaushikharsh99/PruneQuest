"""Sample from the student and retain only the tokens and scores needed for recovery."""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, replace

import torch
import torch.nn.functional as F

from prunequest.benchmarks.base import BenchmarkSample


@dataclass
class RolloutBatch:
    """Each contiguous group of rows contains completions for a single prompt."""

    input_ids: torch.Tensor          # [prompts * group_size, prompt_width + steps]
    attention_mask: torch.Tensor     # same shape, includes prompt and first EOS
    completion_mask: torch.Tensor    # [prompts * group_size, steps]
    old_logps: torch.Tensor          # detached log probabilities at sampling time
    rewards: torch.Tensor            # [prompts, group_size], preserves prompt membership


@contextmanager
def _disable_dropout(model):
    training = model.training
    model.eval()
    try:
        yield
    finally:
        model.train(training)


def _positions(mask: torch.Tensor) -> torch.Tensor:
    # Rows have different amounts of left padding. The first real token has position 0.
    return (mask.long().cumsum(dim=1) - 1).clamp_min(0)


def completion_logps(model, batch: RolloutBatch) -> torch.Tensor:
    """Re-score the exact sampled suffix with gradients, excluding prompt and padding."""
    steps = batch.completion_mask.shape[1]
    if steps == 0 or not batch.completion_mask.any(dim=1).all():
        raise ValueError("Each rollout must contain a completion token.")
    with _disable_dropout(model):
        logits = model(
            input_ids=batch.input_ids,
            attention_mask=batch.attention_mask,
            position_ids=_positions(batch.attention_mask),
            use_cache=False,
        ).logits
    # The final prompt position predicts the first generated token.
    scores = logits[:, -steps - 1:-1, :].float()
    targets = batch.input_ids[:, -steps:]
    logps = -F.cross_entropy(scores.flatten(0, 1), targets.flatten(), reduction="none")
    return logps.view_as(targets).masked_fill(~batch.completion_mask, 0.0)


def _eos_ids(model, tokenizer) -> list[int]:
    eos = getattr(getattr(model, "generation_config", None), "eos_token_id", None)
    stops = set(eos if isinstance(eos, (list, tuple)) else [eos])
    stops.add(tokenizer.eos_token_id)
    return sorted(token for token in stops if token is not None)


@torch.no_grad()
def sample_rollouts(
    model,
    tokenizer,
    samples: Sequence[BenchmarkSample],
    format_prompt: Callable,
    verify: Callable[[str, str], float],
    *,
    num_generations: int,
    max_new_tokens: int,
    max_length: int,
    seed: int,
    device: str,
) -> RolloutBatch:
    """Draw unfiltered, temperature-one samples. Only the verifier receives the gold answer."""
    if not samples or min(num_generations, max_new_tokens, max_length) < 1:
        raise ValueError("Rollouts require samples and positive generation and length budgets.")
    prompts = [format_prompt(tokenizer, replace(sample, gold_answer="")) for sample in samples]
    encoded = [tokenizer.encode(prompt) for prompt in prompts]
    if any(not ids for ids in encoded):
        raise ValueError("Cannot sample from an empty prompt.")
    width = max(map(len, encoded))
    if width + max_new_tokens > max_length:
        raise ValueError("Prompt and generation budget exceed max_length. Increase the limit or shorten the prompt.")

    stops = _eos_ids(model, tokenizer)
    pad = tokenizer.pad_token_id
    if pad is None:
        if not stops:
            raise ValueError("Rollouts require a pad or EOS token.")
        pad = stops[0]
    prefixes = [[pad] * (width - len(ids)) + ids for ids in encoded]
    ids = torch.tensor(prefixes, device=device).repeat_interleave(num_generations, dim=0)
    lengths = torch.tensor(list(map(len, encoded)), device=device).repeat_interleave(num_generations)
    attention = torch.arange(width, device=device) >= (width - lengths[:, None])
    active = torch.ones(len(ids), dtype=torch.bool, device=device)
    stop_ids = torch.tensor(stops, dtype=torch.long, device=device)
    generator = torch.Generator(device=device).manual_seed(seed)
    old_logps = []
    cache = {}
    with _disable_dropout(model):
        for _ in range(max_new_tokens):
            positions = _positions(attention)
            inputs = {"input_ids": ids, "position_ids": positions}
            if cache:
                inputs = {"input_ids": ids[:, -1:], "position_ids": positions[:, -1:]}
            output = model(**inputs, **cache, attention_mask=attention, use_cache=True)
            # Transformers versions expose the KV cache under different names.
            cache = {}
            for key in ("cache", "past_key_values"):
                if getattr(output, key, None) is not None:
                    cache[key] = getattr(output, key)
                    break
            # Sample and record probabilities from the same categorical distribution.
            log_probs = output.logits[:, -1].float().log_softmax(-1)
            del output
            if not torch.isfinite(log_probs).all():
                raise ValueError("Student produced non-finite sampling log probabilities.")
            token = torch.multinomial(log_probs.exp(), 1, generator=generator)
            chosen = log_probs.gather(1, token).squeeze(1)
            old_logps.append(chosen.masked_fill(~active, 0.0))
            token = token.masked_fill(~active[:, None], pad)
            ids = torch.cat((ids, token), dim=1)
            attention = torch.cat((attention, active[:, None]), dim=1)
            # Mark finished rows after appending, even when pad and EOS share an ID.
            active = active & ~torch.isin(token[:, 0], stop_ids)
            if not active.any():
                break

    completion_mask = attention[:, width:]
    suffixes = ids[:, width:].tolist()
    sizes = completion_mask.sum(1).tolist()
    rewards = []
    for i, (suffix, size) in enumerate(zip(suffixes, sizes)):
        answer = tokenizer.decode(suffix[:size], skip_special_tokens=True)
        rewards.append(verify(answer, samples[i // num_generations].gold_answer))
    rewards = torch.tensor(rewards, device=device, dtype=torch.float32).view(len(samples), num_generations)
    if not torch.isfinite(rewards).all():
        raise ValueError("Verifier returned a non-finite reward.")
    return RolloutBatch(ids, attention, completion_mask, torch.stack(old_logps, dim=1), rewards)
