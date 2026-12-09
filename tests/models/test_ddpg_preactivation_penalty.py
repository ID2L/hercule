"""The opt-in pre-tanh penalty on DDPG's actor: off is bit-identical, on is pinned numerically."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models.ddpg import DDPGHyperParams, DDPGModel


def _configured(**overrides) -> DDPGModel:
    model = DDPGModel()
    env = gym.make("Pendulum-v1")
    assert model.configure(env, {"seed": 3, "learning_starts": 0, "batch_size": 4, **overrides})
    model.env = env
    return model


def _observations(model: DDPGModel, count: int = 8) -> torch.Tensor:
    rng = np.random.default_rng(0)
    return model._as_network_input(rng.uniform(-1, 1, size=(count, 3)).astype(np.float32))


def _actor_gradients(model: DDPGModel, observations: torch.Tensor) -> list[torch.Tensor]:
    """Run the model's own actor loss and return the actor parameters' gradients."""
    model._actor_optimizer.zero_grad(set_to_none=True)
    # Replace the optimizer step so only the gradients are observed.
    model._actor_optimizer.step = lambda *args, **kwargs: None  # type: ignore[method-assign]
    model._update_actor(observations)
    return [p.grad.detach().clone() for p in model._actor.parameters()]


@pytest.mark.unit
def test_the_penalty_defaults_to_off() -> None:
    assert DDPGHyperParams().actor_preactivation_penalty == 0.0
    with pytest.raises(ValueError):
        DDPGHyperParams(actor_preactivation_penalty=-0.1)


@pytest.mark.unit
def test_with_no_penalty_the_actor_step_is_bit_identical_to_the_original_formula() -> None:
    model = _configured()
    reference = _configured()
    observations = _observations(model)

    model._update_actor(observations)

    # The pre-change formula, on a same-seed twin.
    with reference._frozen_critic():
        loss = -reference._critic(observations, reference._actor(observations)).mean()
        reference._actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        reference._actor_optimizer.step()

    for live, expected in zip(model._actor.parameters(), reference._actor.parameters(), strict=True):
        assert torch.equal(live, expected)


@pytest.mark.unit
def test_the_penalty_adds_two_lambda_mean_pre_to_the_head_bias_gradient() -> None:
    penalty = 0.5
    plain = _configured()
    penalised = _configured(actor_preactivation_penalty=penalty)
    observations = _observations(plain)

    plain_grads = _actor_gradients(plain, observations)
    penalised_grads = _actor_gradients(penalised, observations)

    assert any(not torch.equal(a, b) for a, b in zip(plain_grads, penalised_grads, strict=True))

    with torch.no_grad():
        mean_pre = plain._actor.pre_activation(observations).mean(dim=0)
    plain_bias_grad, penalised_bias_grad = plain_grads[-1], penalised_grads[-1]  # head.bias is the last parameter
    assert plain_bias_grad.shape == mean_pre.shape
    assert torch.allclose(penalised_bias_grad, plain_bias_grad + 2.0 * penalty * mean_pre, atol=1e-6)
    assert float(mean_pre.abs().max()) > 1e-4, "the check would be vacuous with a zero pre-activation"


@pytest.mark.unit
def test_a_large_penalty_keeps_the_pre_activation_small_where_the_plain_actor_saturates() -> None:
    """A critic that always rewards a larger action drives the plain actor into saturation."""
    plain = _configured(actor_learning_rate=0.05)
    penalised = _configured(actor_learning_rate=0.05, actor_preactivation_penalty=5.0)
    observations = _observations(plain)

    for model in (plain, penalised):
        with torch.no_grad():
            for parameter in model._critic.parameters():
                parameter.zero_()
            # Q(s, a) = relu(a): increasing in the action, so the plain actor always pushes pre upward.
            model._critic.head[0].bias.fill_(0.0)
            model._critic.head[0].weight[0, -1] = 1.0
            model._critic.head[2].weight[0, 0] = 1.0
        for _ in range(300):
            model._update_actor(observations)

    def peak(model: DDPGModel) -> float:
        with torch.no_grad():
            return float(model._actor.pre_activation(observations).abs().max())

    assert peak(penalised) < 0.5 * peak(plain)
    assert peak(penalised) < 2.0


@pytest.mark.unit
def test_the_penalty_leaves_the_critic_untouched() -> None:
    model = _configured(actor_preactivation_penalty=1.0)
    observations = _observations(model)
    critic_before = [p.detach().clone() for p in model._critic.parameters()]

    model._update_actor(observations)

    for before, after in zip(critic_before, model._critic.parameters(), strict=True):
        assert torch.equal(before, after)
        assert after.grad is None
        assert after.requires_grad is True
