"""Same seed, same run; different seed, different run."""

import gymnasium as gym
import pytest
import torch

from hercule.models.ppo import PPOModel


def _train(seed: int) -> tuple[PPOModel, list[float]]:
    env = gym.make("Pendulum-v1")
    model = PPOModel()
    assert model.configure(env, {"seed": seed, "n_steps": 64, "batch_size": 16, "n_epochs": 2})
    model.env = env
    rewards = [model.run_epoch(train_mode=True).reward for _ in range(2)]
    return model, rewards


def _flat(model: PPOModel) -> torch.Tensor:
    return torch.cat([p.detach().flatten() for net in model._networks().values() for p in net.parameters()])


@pytest.mark.unit
def test_same_seed_is_bit_identical() -> None:
    first, rewards_first = _train(7)
    second, rewards_second = _train(7)
    assert rewards_first == rewards_second
    for name in ("actor", "critic"):
        a, b = first._networks()[name].state_dict(), second._networks()[name].state_dict()
        assert a.keys() == b.keys()
        assert all(torch.equal(a[key], b[key]) for key in a)


@pytest.mark.unit
def test_different_seeds_differ() -> None:
    first, _ = _train(1)
    second, _ = _train(2)
    assert not torch.equal(_flat(first), _flat(second))
