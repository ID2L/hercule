"""Registry, defaults, space gating and initialisation of PPO."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models import get_available_models
from hercule.models.ppo import PPOHyperParams, PPOModel


def _configured(**overrides) -> PPOModel:
    env = gym.make("Pendulum-v1")
    model = PPOModel()
    assert model.configure(env, overrides)
    model.env = env
    return model


@pytest.mark.unit
def test_registry_has_ppo() -> None:
    assert get_available_models()["ppo"] is PPOModel


@pytest.mark.unit
def test_defaults_match_the_spec() -> None:
    params = PPOHyperParams()
    assert params.learning_rate == 3e-4
    assert params.n_steps == 2048
    assert params.batch_size == 64
    assert params.n_epochs == 10
    assert params.discount_factor == 0.99
    assert params.gae_lambda == 0.95
    assert params.clip_range == 0.2
    assert params.vf_coef == 0.5
    assert params.ent_coef == 0.0
    assert params.max_grad_norm == 0.5
    assert params.normalize_advantage is True
    assert params.log_std_init == -0.5
    assert params.normalize_reward is True
    assert params.frame_stack == 0
    assert params.seed == 42


@pytest.mark.unit
def test_discrete_action_space_is_refused() -> None:
    assert PPOModel().configure(gym.make("CartPole-v1"), {}) is False


@pytest.mark.unit
def test_initialisation() -> None:
    model = _configured()
    actor, critic = model._actor, model._critic
    assert torch.all(actor.log_std == -0.5)
    assert torch.all(actor.mean_head.bias == 0)
    assert torch.all(critic.value_head.bias == 0)
    # Orthogonal gain 0.01 on a (1, 128) weight: the single row has norm 0.01.
    assert actor.mean_head.weight.norm().item() == pytest.approx(0.01, rel=1e-4)
    # Gain 1.0 for the value head.
    assert critic.value_head.weight.norm().item() == pytest.approx(1.0, rel=1e-4)


@pytest.mark.unit
def test_networks_and_single_optimizer() -> None:
    model = _configured()
    assert set(model._networks()) == {"actor", "critic"}
    assert set(model._optimizers()) == {"ppo"}
    optimizer = model._optimizers()["ppo"]
    assert optimizer.defaults["eps"] == 1e-5
    assert len(optimizer.param_groups) == 1
    ids = {id(p) for p in optimizer.param_groups[0]["params"]}
    assert id(model._actor.log_std) in ids
    assert ids == {id(p) for p in [*model._actor.parameters(), *model._critic.parameters()]}
    assert np.isclose(optimizer.param_groups[0]["lr"], 3e-4)
