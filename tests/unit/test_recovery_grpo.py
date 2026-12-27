"""Token-level GRPO checks with no optional ML dependencies."""

import math

import pytest
import torch

from prunequest.recovery import RecoveryConfig
from prunequest.recovery.preferences import group_advantages, grpo_loss


def test_group_advantages_center_each_prompt_and_zero_ties():
    rewards = torch.tensor([[0., 1., 1.], [3., 3., 4.], [1., 1., 1.]])
    advantages = group_advantages(rewards)
    torch.testing.assert_close(advantages.mean(1), torch.zeros(3))
    torch.testing.assert_close(advantages.std(1, unbiased=False), torch.tensor([1., 1., 0.]))
    assert advantages[2].count_nonzero() == 0
    assert torch.isfinite(advantages).all()


def test_unit_ratios_zero_loss_nonzero_gradient_and_padding_invariance():
    rewards = torch.tensor([[1., 0.], [1., 1.]])
    mask = torch.tensor([[1, 1], [1, 0], [1, 1], [1, 0]], dtype=torch.bool)
    policy = torch.full((4, 2), -2., requires_grad=True)
    old = policy.detach().clone()
    old[~mask] = -1e4
    old.requires_grad_()
    reference = torch.tensor([[-2., -2.], [-2., 1e4], [-1., -1.], [-1., -1.]], requires_grad=True)

    loss, metrics = grpo_loss(policy, old, reference, rewards, mask, beta=0.1, epsilon=0.2)
    assert metrics["ratio_mean"] == 1.0
    assert metrics["sampled_kl"] == 0.0
    assert metrics["advantage_std"] == 1.0
    assert loss.item() == pytest.approx(0.0)
    loss.backward()
    # Average each completion over its own valid length before averaging completions.
    torch.testing.assert_close(policy.grad, torch.tensor([[-0.25, -0.25], [0.5, 0.], [0., 0.], [0., 0.]]))
    assert old.grad is None and reference.grad is None


def test_clip_positive_and_negative_advantages_in_opposite_directions():
    old = torch.full((2, 1), -2.)
    policy = (old + torch.tensor([[2.], [0.5]]).log()).requires_grad_()
    loss, metrics = grpo_loss(
        policy, old, policy.detach(), torch.tensor([[1., 0.]]),
        torch.ones_like(old, dtype=torch.bool), beta=0.1, epsilon=0.2,
    )
    assert loss.item() == pytest.approx(-(1.2 - 0.8) / 2)
    assert metrics["ratio_mean"] == pytest.approx(1.25)
    loss.backward()
    assert policy.grad.count_nonzero() == 0


def test_reference_kl_regularizes_the_loss_independently_of_the_old_policy():
    policy = torch.full((2, 1), -2., requires_grad=True)
    reference = torch.full_like(policy, -1.)
    loss, metrics = grpo_loss(
        policy, policy.detach(), reference, torch.tensor([[1., 0.]]),
        torch.ones_like(policy, dtype=torch.bool), beta=0.25, epsilon=0.2,
    )
    assert metrics["ratio_mean"] == 1.0
    assert metrics["sampled_kl"] == pytest.approx(math.e - 2)
    assert loss.item() == pytest.approx(0.25 * (math.e - 2))
    loss.backward()
    assert policy.grad.sum().item() == pytest.approx(0.25 * (1 - math.e))


@pytest.mark.parametrize("epsilon", [0, 1, float("nan")])
def test_invalid_clip_interval(epsilon):
    with pytest.raises(ValueError):
        RecoveryConfig(method="grpo", clip_epsilon=epsilon)
