"""PPO's objectives and loop behaviour: log-density, surrogate, purity, cadence, bounds."""

import random

import gymnasium as gym
import numpy as np
import pytest
import torch

import hercule.environnements  # noqa: F401 -- registers AsymmetricOracle-v0
from hercule.environnements.oracle import ENVIRONMENT_ID
from hercule.models.ppo import PPOModel, clipped_surrogate_loss


def _model(env_id: str = "Pendulum-v1", **overrides) -> PPOModel:
    env = gym.make(env_id)
    model = PPOModel()
    assert model.configure(env, overrides)
    model.env = env
    return model


@pytest.mark.unit
def test_log_prob_matches_the_textbook_formula() -> None:
    model = _model()
    actor = model._actor
    observation = torch.tensor([[0.3, 0.5, 0.7]])
    z = torch.tensor([[0.4]])
    log_prob, mean = actor.log_prob(observation, z)

    std = actor.clamped_log_std().exp()
    gaussian = torch.distributions.Normal(mean, std).log_prob(z).sum(-1)
    textbook = gaussian - torch.log(1.0 - torch.tanh(z) ** 2).sum(-1)
    assert log_prob.item() == pytest.approx(textbook.item(), abs=1e-5)


@pytest.mark.unit
def test_clipped_surrogate_on_hand_numbers() -> None:
    clip = 0.2
    old = torch.zeros(4)
    new = torch.log(torch.tensor([1.5, 0.5, 1.1, 0.9]))
    adv = torch.tensor([1.0, -1.0, 2.0, -2.0])
    # ratio 1.5, A>0 -> min(1.5, 1.2) = 1.2 (clipped)
    # ratio 0.5, A<0 -> min(-0.5, -0.8) = -0.8 (clipped)
    # ratio 1.1, A=2 -> min(2.2, 2.2) = 2.2 (inside the range)
    # ratio 0.9, A=-2 -> min(-1.8, -1.8) = -1.8 (inside the range)
    expected = -(1.2 - 0.8 + 2.2 - 1.8) / 4.0
    assert clipped_surrogate_loss(new, old, adv, clip).item() == pytest.approx(expected, abs=1e-6)

    # The clipped terms carry no gradient with respect to the ratio.
    new_g = new.clone().requires_grad_(True)
    clipped_surrogate_loss(new_g, old, adv, clip).backward()
    assert new_g.grad[0].item() == 0.0
    assert new_g.grad[1].item() == 0.0
    assert new_g.grad[2].item() != 0.0


@pytest.mark.unit
def test_evaluation_is_pure_and_deterministic() -> None:
    model = _model(n_steps=100000)
    model.run_epoch(train_mode=True)

    def snapshot() -> tuple:
        return (
            len(model._rollout),
            model._reward_scaler.state_dict(),
            model._step_count,
            model._epoch_count,
            model._update_count,
            torch.get_rng_state().clone(),
            random.getstate(),
            repr(model._rng.bit_generator.state),
        )

    before = snapshot()
    model.run_epoch(train_mode=False)
    after = snapshot()
    assert before[:5] == after[:5]
    assert torch.equal(before[5], after[5])
    assert before[6:] == after[6:]

    observation = np.array([0.5, 0.5, 0.1], dtype=np.float32)
    first = model.act(observation, training=False)
    second = model.act(observation, training=False)
    np.testing.assert_array_equal(first, second)


@pytest.mark.unit
def test_update_cadence_mid_episode() -> None:
    model = _model(n_steps=50, batch_size=25, n_epochs=1)
    model.run_epoch(train_mode=True)
    assert model._update_count == 4
    assert len(model._rollout) == 0


@pytest.mark.unit
def test_partial_rollout_remains_after_the_episode() -> None:
    model = _model(n_steps=64, batch_size=32, n_epochs=1)
    model.run_epoch(train_mode=True)
    assert model._update_count == 3
    assert len(model._rollout) == 200 - 3 * 64


@pytest.mark.unit
def test_actions_stay_inside_asymmetric_bounds() -> None:
    model = _model(ENVIRONMENT_ID, n_steps=100000)
    env = model.env
    for training in (True, False):
        observation, _ = env.reset(seed=0)
        model.begin_episode()
        for _ in range(20):
            action = np.asarray(
                model._select_action(observation, training=training)[0] if training else model.predict(observation),
                dtype=np.float32,
            )
            assert env.action_space.contains(action), action
            observation, _, terminated, truncated, _ = env.step(action)
            if terminated or truncated:
                break


def test_a_one_element_minibatch_leaves_every_weight_finite() -> None:
    """n_steps = 65 with batch_size 64 leaves a last minibatch of one transition.

    Its advantage standard deviation is undefined (NaN in torch); normalising it would
    write NaN into every parameter at the next optimizer step.
    """
    env = gym.make("Pendulum-v1")
    model = PPOModel()
    assert model.configure(env, {"n_steps": 65, "batch_size": 64, "n_epochs": 1, "seed": 0})
    model.env = env
    model.run_epoch(train_mode=True)
    assert model._update_count == 3
    for module in model._networks().values():
        for parameter in module.parameters():
            assert torch.isfinite(parameter).all()
