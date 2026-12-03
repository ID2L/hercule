"""DDPG checkpointing: everything the checkpoint carries must come back exactly.

The replay buffer is NOT checkpointed (see `OffPolicyReplayModel._export`), so the
resume assertions are on what IS stored: every network including both delayed copies,
both optimizers, the three random streams and the counters.
"""

import copy
import json
import random

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models.ddpg import DDPGModel


HYPERPARAMETERS = {
    "learning_starts": 10,
    "batch_size": 8,
    "replay_buffer_size": 256,
    "exploration_noise_std": 0.3,
    "seed": 5,
}


def _trained(epochs: int = 4) -> DDPGModel:
    env = gym.make("Pendulum-v1")
    model = DDPGModel()
    assert model.configure(env, HYPERPARAMETERS)
    model.env = env
    for _ in range(epochs):
        model.run_epoch(train_mode=True)
    return model


def _fresh(**overrides) -> DDPGModel:
    env = gym.make("Pendulum-v1")
    model = DDPGModel()
    assert model.configure(env, {**HYPERPARAMETERS, **overrides})
    model.env = env
    return model


@pytest.mark.unit
def test_round_trip_restores_every_network_optimizer_stream_and_counter(tmp_path) -> None:
    trained = _trained()
    torch.rand(3)  # make the torch stream demonstrably non-fresh

    networks_before = {n: copy.deepcopy(m.state_dict()) for n, m in trained._networks().items()}
    optimizers_before = {n: copy.deepcopy(o.state_dict()) for n, o in trained._optimizers().items()}
    torch_rng_before = torch.get_rng_state().clone()
    python_random_before = random.getstate()
    numpy_before = copy.deepcopy(trained._rng.bit_generator.state)
    steps_before, epochs_before = trained._step_count, trained._epoch_count

    # Sanity: training moved everything the assertions below claim to restore.
    assert set(networks_before) == {"actor", "critic", "actor_target", "critic_target"}
    assert set(optimizers_before) == {"actor", "critic"}
    for name, state in optimizers_before.items():
        assert state["state"], f"{name} optimizer never stepped"
    assert any(
        not torch.equal(networks_before["critic"][k], networks_before["critic_target"][k])
        for k in networks_before["critic"]
    )
    assert any(
        not torch.equal(networks_before["actor"][k], networks_before["actor_target"][k])
        for k in networks_before["actor"]
    )
    assert numpy_before != np.random.default_rng(HYPERPARAMETERS["seed"]).bit_generator.state
    assert steps_before > 0 and epochs_before == 4

    trained.save(tmp_path)

    fresh = _fresh()
    assert fresh._step_count == 0
    assert all(not o.state_dict()["state"] for o in fresh._optimizers().values())
    assert not torch.equal(torch.get_rng_state(), torch_rng_before)
    fresh.load(tmp_path)

    for name, module in fresh._networks().items():
        for key, value in networks_before[name].items():
            assert torch.equal(module.state_dict()[key], value), f"{name}.{key} diverged"

    for name, optimizer in fresh._optimizers().items():
        after, before = optimizer.state_dict(), optimizers_before[name]
        assert after["param_groups"] == before["param_groups"]
        assert set(after["state"]) == set(before["state"])
        for param_id, buffers in before["state"].items():
            for key, value in buffers.items():
                restored = after["state"][param_id][key]
                if isinstance(value, torch.Tensor):
                    assert torch.equal(restored, value), f"{name} buffer {key} diverged"
                else:
                    assert restored == value

    assert torch.equal(torch.get_rng_state(), torch_rng_before)
    assert random.getstate() == python_random_before
    assert fresh._rng.bit_generator.state == numpy_before
    assert fresh._step_count == steps_before
    assert fresh._epoch_count == epochs_before


@pytest.mark.unit
def test_first_post_resume_action_and_noise_draw_equal_the_original(tmp_path) -> None:
    trained = _trained()
    trained.save(tmp_path)
    fresh = _fresh()
    fresh.load(tmp_path)

    observation = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    # Past warmup, so the actor plus the checkpointed noise stream drive the action.
    assert trained._step_count >= HYPERPARAMETERS["learning_starts"]

    original = trained.act(observation, training=True)
    resumed = fresh.act(observation, training=True)

    assert np.array_equal(original, resumed)
    assert trained._rng.bit_generator.state == fresh._rng.bit_generator.state


@pytest.mark.unit
def test_a_resumed_run_continues_identically_once_the_buffer_is_copied(tmp_path) -> None:
    """With the (non-checkpointed) buffer copied across, both runs continue bit-identically."""
    trained = _trained()
    trained.save(tmp_path)

    fresh = _fresh()
    fresh.load(tmp_path)
    fresh._replay_buffer.buffer.extend(trained._replay_buffer.buffer)
    # The reset seed is consumed on first reset only; both sides must be past it.
    assert trained._needs_seeded_reset is False and fresh._needs_seeded_reset is False
    # The environment's own generator is not checkpointed; align the two environments so
    # the comparison is about the model alone.
    trained.env.reset(seed=123)
    fresh.env.reset(seed=123)

    state = random.getstate()
    torch_state = torch.get_rng_state().clone()
    result_a = trained.run_epoch(train_mode=True)
    random.setstate(state)
    torch.set_rng_state(torch_state)
    result_b = fresh.run_epoch(train_mode=True)

    assert result_a.reward == result_b.reward
    for name, module in trained._networks().items():
        for key, value in module.state_dict().items():
            assert torch.equal(fresh._networks()[name].state_dict()[key], value), f"{name}.{key} diverged"


@pytest.mark.unit
def test_load_from_dict_serves_the_play_path(tmp_path) -> None:
    trained = _trained()
    trained.save(tmp_path)
    model_data = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))

    player = _fresh(seed=99)
    player.load_from_dict(model_data)

    observation = np.array([0.1, -0.2, 0.3], dtype=np.float32)
    assert np.array_equal(player.act(observation, training=False), trained.act(observation, training=False))


@pytest.mark.unit
def test_a_frame_stack_mismatch_rebuilds_the_networks(tmp_path) -> None:
    trained = _trained()
    trained.save(tmp_path)
    # Rebuild a model whose single-frame saved state is loaded into a stack-2 configuration.
    stacked = _fresh(frame_stack=2)
    assert stacked._stacked_observation_shape == (9,)

    stacked.load(tmp_path)

    assert stacked.get_hyperparameters().frame_stack == 0
    assert stacked._stacked_observation_shape == (3,)
    for key, value in trained._actor.state_dict().items():
        assert torch.equal(stacked._actor.state_dict()[key], value)


@pytest.mark.unit
def test_an_unconfigured_model_exports_nothing() -> None:
    assert DDPGModel()._export() == {}
