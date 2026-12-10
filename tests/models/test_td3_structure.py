"""Structural properties of TD3: discovery, defaults, space support, initial weights."""

import gymnasium as gym
import pytest
import torch

from hercule.environnements.spaces_checker import SpaceKind
from hercule.models import create_model, get_available_models
from hercule.models.ddpg import DDPGHyperParams, DDPGModel
from hercule.models.td3 import TD3HyperParams, TD3Model


def _configured(model_class=TD3Model, **overrides):
    model = model_class()
    env = gym.make("Pendulum-v1")
    assert model.configure(env, {"seed": 3, "learning_starts": 0, "batch_size": 4, **overrides})
    model.env = env
    return model


@pytest.mark.unit
def test_td3_is_registered_and_creatable() -> None:
    assert get_available_models()["td3"] is TD3Model
    assert isinstance(create_model("td3"), TD3Model)
    assert TD3Model.model_name == "td3"
    assert issubclass(TD3Model, DDPGModel)


@pytest.mark.unit
def test_typed_hyperparameters_are_td3s() -> None:
    model = _configured()
    assert isinstance(model.get_hyperparameters(), TD3HyperParams)


@pytest.mark.unit
def test_supported_spaces_is_box_box_only() -> None:
    assert TD3Model.supported_spaces == frozenset({(SpaceKind.BOX, SpaceKind.BOX)})


@pytest.mark.unit
def test_configure_rejects_a_discrete_action_space() -> None:
    assert TD3Model().configure(gym.make("CartPole-v1"), {}) is False


@pytest.mark.unit
def test_hyperparameter_defaults() -> None:
    defaults = TD3HyperParams()
    assert defaults.policy_delay == 2
    assert defaults.target_policy_noise == 0.2
    assert defaults.target_noise_clip == 0.5
    assert defaults.actor_learning_rate == 3e-4
    assert defaults.critic_learning_rate == 3e-4
    # Everything else is DDPG's.
    ddpg = DDPGHyperParams()
    for name in ("discount_factor", "tau", "batch_size", "replay_buffer_size", "step_modulo", "learning_starts"):
        assert getattr(defaults, name) == getattr(ddpg, name)
    assert defaults.exploration_noise_std == ddpg.exploration_noise_std
    assert defaults.actor_preactivation_penalty == 0.0
    assert defaults.learning_starts == 1000
    assert defaults.replay_buffer_size == 100000


@pytest.mark.unit
def test_invalid_td3_hyperparameters_are_rejected() -> None:
    with pytest.raises(ValueError):
        TD3HyperParams(policy_delay=0)
    with pytest.raises(ValueError):
        TD3HyperParams(target_policy_noise=-0.1)
    with pytest.raises(ValueError):
        TD3HyperParams(target_noise_clip=-0.1)


@pytest.mark.unit
def test_there_are_six_networks_three_optimizers_and_three_target_pairs() -> None:
    model = _configured()
    assert set(model._networks()) == {
        "actor",
        "critic",
        "actor_target",
        "critic_target",
        "critic_2",
        "critic_2_target",
    }
    assert set(model._optimizers()) == {"actor", "critic", "critic_2"}
    pairs = list(model._target_pairs())
    assert len(pairs) == 3
    assert (model._critic_2, model._critic_2_target) in pairs
    assert all(not p.requires_grad for p in model._critic_2_target.parameters())


@pytest.mark.unit
def test_first_four_networks_equal_ddpgs_for_the_same_seed() -> None:
    """SC-004: the second critic is built AFTER DDPG's four, so their weights are unchanged."""
    td3 = _configured(TD3Model, seed=11)
    ddpg = _configured(DDPGModel, seed=11)
    for name in ("actor", "critic", "actor_target", "critic_target"):
        td3_state = td3._networks()[name].state_dict()
        ddpg_state = ddpg._networks()[name].state_dict()
        assert td3_state.keys() == ddpg_state.keys()
        for key, value in ddpg_state.items():
            assert torch.equal(td3_state[key], value), f"{name}.{key} differs from DDPG's"


@pytest.mark.unit
def test_second_critic_is_independently_initialised() -> None:
    model = _configured()
    first = model._critic.state_dict()
    second = model._critic_2.state_dict()
    assert any(not torch.equal(first[k], second[k]) for k in first)
    # ...and its delayed copy starts equal to it.
    for key, value in second.items():
        assert torch.equal(model._critic_2_target.state_dict()[key], value)


@pytest.mark.unit
def test_gradient_step_counter_starts_at_zero_on_every_configure() -> None:
    model = _configured()
    model._gradient_step_count = 7
    assert model.configure(model.env, {"seed": 3, "learning_starts": 0, "batch_size": 4})
    assert model._gradient_step_count == 0
