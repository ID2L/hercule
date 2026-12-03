"""`seed` must control every source of randomness in DDPG."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models.ddpg import DDPGModel


def _train(seed: int, epochs: int = 4) -> tuple[DDPGModel, list[float]]:
    env = gym.make("Pendulum-v1")
    model = DDPGModel()
    assert model.configure(
        env,
        {
            "seed": seed,
            "learning_starts": 20,
            "batch_size": 8,
            "replay_buffer_size": 128,
            "exploration_noise_std": 0.3,
        },
    )
    model.env = env
    rewards = [model.run_epoch(train_mode=True).reward for _ in range(epochs)]
    return model, rewards


def _parameters(model: DDPGModel) -> dict[str, torch.Tensor]:
    return {
        f"{network}.{name}": tensor
        for network, module in model._networks().items()
        for name, tensor in module.state_dict().items()
    }


@pytest.mark.unit
def test_same_seed_gives_bit_identical_weights_and_rewards() -> None:
    model_a, rewards_a = _train(seed=11)
    model_b, rewards_b = _train(seed=11)

    assert rewards_a == rewards_b
    a, b = _parameters(model_a), _parameters(model_b)
    assert a.keys() == b.keys()
    for name in a:
        assert torch.equal(a[name], b[name]), f"{name} diverged despite an identical seed"
    assert model_a._rng.bit_generator.state == model_b._rng.bit_generator.state


@pytest.mark.unit
def test_different_seeds_diverge() -> None:
    model_a, _ = _train(seed=1)
    model_b, _ = _train(seed=2)
    a, b = _parameters(model_a), _parameters(model_b)
    assert any(not torch.equal(a[name], b[name]) for name in a)


@pytest.mark.unit
def test_the_trained_weights_actually_moved_from_initialisation() -> None:
    """Guards the determinism test against passing on a model that never trained."""
    trained, _ = _train(seed=5)
    untrained = DDPGModel()
    assert untrained.configure(
        gym.make("Pendulum-v1"), {"seed": 5, "learning_starts": 20, "batch_size": 8, "replay_buffer_size": 128}
    )
    t, u = _parameters(trained), _parameters(untrained)
    assert any(not torch.equal(t[name], u[name]) for name in t if name.startswith(("actor.", "critic.")))
    assert np.isfinite(next(iter(t.values())).numpy()).all()
