"""Structural properties of DDPG that no score or size criterion can detect."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.environnements.spaces_checker import SpaceKind
from hercule.models import create_model, get_available_models
from hercule.models.ddpg import DDPGHyperParams, DDPGModel


def _box_env() -> gym.Env:
    return gym.make("Pendulum-v1")


def _configured(**overrides) -> DDPGModel:
    model = DDPGModel()
    env = _box_env()
    assert model.configure(env, {"seed": 3, "learning_starts": 0, **overrides})
    model.env = env
    return model


@pytest.mark.unit
def test_ddpg_is_registered_and_creatable() -> None:
    assert get_available_models()["ddpg"] is DDPGModel
    assert isinstance(create_model("ddpg"), DDPGModel)


@pytest.mark.unit
def test_supported_spaces_is_box_box_only() -> None:
    assert DDPGModel.supported_spaces == frozenset({(SpaceKind.BOX, SpaceKind.BOX)})


@pytest.mark.unit
def test_configure_rejects_a_discrete_action_space() -> None:
    env = gym.make("CartPole-v1")
    assert DDPGModel().configure(env, {}) is False


@pytest.mark.unit
def test_hyperparameter_defaults() -> None:
    defaults = DDPGHyperParams()
    assert defaults.actor_learning_rate == 1e-4
    assert defaults.critic_learning_rate == 1e-3
    assert defaults.discount_factor == 0.99
    assert defaults.tau == 0.005
    assert defaults.batch_size == 256
    assert defaults.replay_buffer_size == 100000
    assert defaults.step_modulo == 1
    assert defaults.learning_starts == 1000
    assert defaults.exploration_noise_std == 0.1
    assert defaults.actor_preactivation_penalty == 0.0
    assert defaults.frame_stack == 0
    assert defaults.seed == 42
    assert "weight_decay" not in DDPGHyperParams.model_fields


@pytest.mark.unit
@pytest.mark.parametrize("tau", [0.0, 1.0])
def test_tau_must_be_strictly_inside_the_unit_interval(tau: float) -> None:
    with pytest.raises(ValueError):
        DDPGHyperParams(tau=tau)


@pytest.mark.unit
def test_negative_exploration_noise_is_rejected() -> None:
    with pytest.raises(ValueError):
        DDPGHyperParams(exploration_noise_std=-0.1)


@pytest.mark.unit
def test_there_is_one_critic_and_four_networks() -> None:
    model = _configured()
    assert set(model._networks()) == {"actor", "critic", "actor_target", "critic_target"}
    assert set(model._optimizers()) == {"actor", "critic"}
    assert not hasattr(model, "_critic_2")


@pytest.mark.unit
def test_no_parameter_tensor_is_shared_between_any_two_networks() -> None:
    model = _configured()
    groups = {name: {id(p) for p in net.parameters()} for name, net in model._networks().items()}
    assert all(groups.values())

    names = sorted(groups)
    for i, first in enumerate(names):
        for second in names[i + 1 :]:
            assert not (groups[first] & groups[second]), f"{first} and {second} share parameter tensors"


@pytest.mark.unit
def test_targets_start_equal_to_live_and_are_frozen() -> None:
    model = _configured()
    for live, delayed in model._target_pairs():
        for live_parameter, delayed_parameter in zip(live.parameters(), delayed.parameters(), strict=True):
            assert torch.equal(live_parameter, delayed_parameter)
            assert delayed_parameter.requires_grad is False
            assert live_parameter.requires_grad is True


@pytest.mark.unit
def test_actor_output_is_confined_to_the_normalised_cube() -> None:
    model = _configured()
    output = model._actor(torch.randn(16, 3) * 1000.0)
    assert output.shape == (16, 1)
    assert float(output.abs().max()) <= 1.0
    assert np.isfinite(output.detach().numpy()).all()
