"""DDPG's action mapping on CarRacing-v3's asymmetric continuous space.

`low = [-1, 0, 0]`, `high = [1, 1, 1]`: forwarding a normalised action unchanged would
apply negative throttle and brake, and Gymnasium would not complain.
"""

import gymnasium as gym
import numpy as np
import pytest

from hercule.models.ddpg import DDPGModel


@pytest.fixture(scope="module")
def car_racing_env():
    env = gym.make("CarRacing-v3", continuous=True)
    yield env
    env.close()


def _model(env: gym.Env, **overrides) -> DDPGModel:
    model = DDPGModel()
    assert model.configure(env, {"seed": 1, "learning_starts": 5, "batch_size": 2, **overrides})
    return model


@pytest.mark.unit
def test_the_real_space_is_the_asymmetric_one(car_racing_env) -> None:
    space = car_racing_env.action_space
    assert np.array_equal(space.low, [-1.0, 0.0, 0.0])
    assert np.array_equal(space.high, [1.0, 1.0, 1.0])


@pytest.mark.unit
def test_normalised_extremes_map_onto_each_dimensions_own_bounds(car_racing_env) -> None:
    model = _model(car_racing_env)
    space = car_racing_env.action_space

    assert np.allclose(model.to_env_action(np.full(3, -1.0)), space.low)
    assert np.allclose(model.to_env_action(np.full(3, 1.0)), space.high)
    assert np.allclose(model.to_env_action(np.zeros(3)), [0.0, 0.5, 0.5])


@pytest.mark.unit
@pytest.mark.parametrize("noise_std", [0.1, 5.0])
def test_every_action_lies_inside_the_space_warmup_and_policy(car_racing_env, noise_std: float) -> None:
    """Warmup (5 steps), then the noisy policy; with std 5.0 the clipping is what keeps it in."""
    model = _model(car_racing_env, exploration_noise_std=noise_std)
    space = car_racing_env.action_space
    observation = np.random.default_rng(0).integers(0, 255, size=(96, 96, 3), dtype=np.uint8)

    clipped_seen = False
    for step in range(30):
        model._step_count = step
        env_action, normalised = model._select_action(observation, training=True)
        assert space.contains(env_action), f"{env_action} is outside {space}"
        assert normalised.dtype == np.float32
        assert normalised.min() >= -1.0 and normalised.max() <= 1.0
        clipped_seen = clipped_seen or bool(np.any(np.abs(normalised) == 1.0))

    if noise_std == 5.0:
        assert clipped_seen, "noise of std 5 never reached the clip; the bound is not being exercised"

    for _ in range(5):
        assert space.contains(model.act(observation, training=False))
        assert space.contains(model.act(observation, training=True))


@pytest.mark.unit
def test_the_stored_action_is_normalised_not_in_environment_coordinates(stub_env_factory) -> None:
    """On a Box [0, 10] the stored action must stay in [-1, 1] while the env action is in [0, 10]."""
    env = stub_env_factory(
        observation_space=gym.spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32),
        action_space=gym.spaces.Box(low=np.array([0.0], dtype=np.float32), high=np.array([10.0], dtype=np.float32)),
        episode_length=12,
    )
    model = DDPGModel()
    assert model.configure(env, {"learning_starts": 0, "batch_size": 4, "seed": 2, "exploration_noise_std": 5.0})
    model.env = env

    model.run_epoch(train_mode=True)

    stored = np.array([transition[1] for transition in model._replay_buffer.buffer])
    assert stored.size > 0
    assert stored.min() >= -1.0 and stored.max() <= 1.0
    env_action, normalised = model._select_action(np.zeros(3, dtype=np.float32), training=True)
    assert env.action_space.contains(env_action)
    assert np.allclose(env_action, 5.0 + 5.0 * normalised)
