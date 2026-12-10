"""PPO checkpoint round-trip."""

import json

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models.ppo import PPOModel


HYPERPARAMETERS = {"n_steps": 64, "batch_size": 16, "n_epochs": 2}


def _fresh() -> PPOModel:
    env = gym.make("Pendulum-v1")
    model = PPOModel()
    assert model.configure(env, dict(HYPERPARAMETERS))
    model.env = env
    return model


def _tensors_equal(a, b) -> bool:
    if isinstance(a, torch.Tensor):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_tensors_equal(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_tensors_equal(x, y) for x, y in zip(a, b, strict=True))
    return a == b


@pytest.mark.unit
def test_round_trip_restores_everything(tmp_path) -> None:
    model = _fresh()
    for _ in range(2):
        model.run_epoch(train_mode=True)
    assert len(model._rollout) > 0  # a partial rollout exists at save time
    model.save(tmp_path)

    payload = json.loads((tmp_path / "model.json").read_text())
    assert payload["format_version"] == 1
    for key in ("networks_b64", "optimizer_state_b64", "rng_state_b64", "update_count", "reward_scaler"):
        assert key in payload

    restored = _fresh()
    restored.load(tmp_path)

    for name in ("actor", "critic"):
        assert _tensors_equal(model._networks()[name].state_dict(), restored._networks()[name].state_dict())
    assert torch.equal(model._actor.log_std, restored._actor.log_std)
    assert _tensors_equal(model._optimizer.state_dict(), restored._optimizer.state_dict())
    assert model._reward_scaler.state_dict() == restored._reward_scaler.state_dict()
    assert restored._update_count == model._update_count > 0
    assert restored._epoch_count == model._epoch_count == 2
    assert restored._step_count == model._step_count == 400
    assert len(restored._rollout) == 0

    for observation in (np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 3.0]), np.array([-0.6, 0.8, -5.0])):
        np.testing.assert_array_equal(
            model.act(observation.astype(np.float32)), restored.act(observation.astype(np.float32))
        )

    # A resumed model keeps training.
    result = restored.run_epoch(train_mode=True)
    assert result.steps_number == 200
