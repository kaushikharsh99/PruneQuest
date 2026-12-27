"""Online preference updates from student completions and a frozen reference."""

import logging
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from prunequest.recovery.rollouts import completion_logps, sample_rollouts

if TYPE_CHECKING:
    from prunequest.recovery.trainer import RecoveryConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PreferenceTask:
    format_prompt: Callable
    verify: Callable[[str, str], float]


def dpo_loss(policy, reference, rewards, mask, beta):
    """One strict best/worst pair per prompt, with first occurrence breaking ties."""
    best, worst = rewards.argmax(dim=1), rewards.argmin(dim=1)
    valid = best != worst
    if not valid.any():
        raise ValueError("DPO requires at least one strict preference.")
    relative = (policy - reference.detach()).masked_fill(~mask, 0.0).sum(-1).view_as(rewards)
    rows = torch.arange(len(rewards), device=rewards.device)[valid]
    margin = relative[rows, best[valid]] - relative[rows, worst[valid]]
    return -F.logsigmoid(beta * margin).mean(), margin.detach().mean()


def sampled_kl(policy, reference, mask):
    """Nonnegative per-token KL estimate on student samples (k3)."""
    delta = (reference.detach() - policy).masked_fill(~mask, 0.0)
    return delta.expm1() - delta


def group_advantages(rewards: torch.Tensor) -> torch.Tensor:
    """Standardize each prompt independently. Equal rewards give zero advantages."""
    rewards = rewards.detach().float()
    centered = rewards - rewards.mean(dim=1, keepdim=True)
    scale = rewards.std(dim=1, unbiased=False, keepdim=True)
    return centered / scale.clamp_min(1e-8)


def grpo_loss(policy, old, reference, rewards, mask, beta, epsilon):
    """DeepSeekMath Eq. 3, with a single on-policy update per sampled batch."""
    advantages = group_advantages(rewards)
    valid = advantages.any(dim=1)
    if not valid.any():
        raise ValueError("GRPO requires a group with distinct rewards.")
    # Exclude tied groups from both the policy gradient and KL penalty.
    rows = valid.repeat_interleave(rewards.shape[1])
    active = mask & rows[:, None]
    advantage = advantages.flatten()[:, None]
    log_ratio = (policy - old.detach()).masked_fill(~active, 0.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon)
    surrogate = torch.minimum(ratio * advantage, clipped * advantage)
    kl = sampled_kl(policy, reference, active)

    # Give each completion equal weight, irrespective of the number of tokens before EOS.
    def mean_per_completion(values):
        totals = values.masked_fill(~active, 0.0).sum(dim=1)
        return (totals[rows] / active[rows].sum(dim=1)).mean()

    loss = mean_per_completion(beta * kl - surrogate)
    return loss, {
        "sampled_kl": mean_per_completion(kl.detach()).item(),
        "ratio_mean": mean_per_completion(ratio.detach()).item(),
        "advantage_std": advantages[valid].std(unbiased=False).item(),
    }


def train_preferences(
    model, reference, tokenizer, samples, task: PreferenceTask,
    config: "RecoveryConfig", optimizer, device: str,
) -> tuple[list[float], list[dict]]:
    """Each attempt draws a fresh batch. An all-tied attempt consumes budget but never updates."""
    losses, history = [], []
    max_length = config.max_length
    for network in (model, reference):
        limit = getattr(getattr(network, "config", None), "max_position_embeddings", None)
        if limit:
            max_length = min(max_length, limit)

    for attempt in range(config.max_steps):
        start = attempt * config.batch_size
        group = [samples[(start + i) % len(samples)] for i in range(config.batch_size)]
        optimizer.zero_grad(set_to_none=True)
        batch = sample_rollouts(
            model, tokenizer, group, task.format_prompt, task.verify,
            num_generations=config.num_generations, max_new_tokens=config.max_new_tokens,
            max_length=max_length, seed=config.seed + attempt, device=device,
        )
        rewards = batch.rewards
        valid = rewards.amax(1) > rewards.amin(1)
        count = int(valid.sum().item())
        metrics = {
            "attempt": attempt + 1, "reward": rewards.mean().item(),
            "valid_groups": count, "skipped_groups": len(group) - count,
            "generated_tokens": int(batch.completion_mask.sum().item()),
        }
        if count:
            with torch.no_grad():
                ref = completion_logps(reference, batch)
            policy = completion_logps(model, batch)
            mask = batch.completion_mask
            if config.method == "grpo":
                loss, stats = grpo_loss(
                    policy, batch.old_logps, ref, rewards, mask, config.beta, config.clip_epsilon,
                )
                metrics.update(stats)
            else:
                loss, margin = dpo_loss(policy, ref, rewards, mask, config.beta)
                kl = sampled_kl(policy.detach(), ref, mask)
                metrics.update(margin=margin.item(), sampled_kl=kl[mask].mean().item())
            metrics["loss"] = loss.item()
            if not all(math.isfinite(value) for value in metrics.values()):
                raise ValueError("Non-finite preference metrics. Update aborted.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0, error_if_nonfinite=True)
            optimizer.step()
            losses.append(metrics["loss"])
        metrics["updates"] = len(losses)
        history.append(metrics)
        logger.info("%s recovery %s", config.method, metrics)

    if not losses:
        raise ValueError(
            f"No strict preferences after {config.max_steps} attempts. All rewards tied. "
            "Check the verifier or increase the generation budget."
        )
    return losses, history
