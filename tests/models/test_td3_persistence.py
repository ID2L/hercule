"""TD3 determinism and checkpointing (SC-002, SC-003, SC-006)."""

import copy
import json
import random

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models.ddpg import DDPGModel
from hercule.models.td3 import TD3Model


HYPERPARAMETERS = {
    "learning_starts": 10,
    "batch_size": 8,
    "replay_buffer_size": 256,
    "exploration_noise_std": 0.3,
    "policy_delay": 2,
    "seed": 5,
}


def _fresh(model_class=TD3Model, **overrides):
    env = gym.make("Pendulum-v1")
    model = model_class()
    parameters = {**HYPERPARAMETERS, **overrides}
    if model_class is DDPGModel:
        parameters.pop("policy_delay")
    assert model.configure(env, parameters)
    model.env = env
    return model


def _trained(epochs: int = 4, **overrides) -> TD3Model:
    model = _fresh(**overrides)
    for _ in range(epochs):
        model.run_epoch(train_mode=True)
    return model


@pytest.mark.unit
def test_same_seed_is_bit_identical() -> None:
    first, second = _trained(seed=9), _trained(seed=9)
    assert first._gradient_step_count > 0
    for name, module in first._networks().items():
        for key, value in module.state_dict().items():
            assert torch.equal(second._networks()[name].state_dict()[key], value), f"{name}.{key} differs"


@pytest.mark.unit
def test_different_seeds_differ() -> None:
    first, second = _trained(seed=1), _trained(seed=2)
    assert any(
        not torch.equal(p, q) for p, q in zip(first._actor.parameters(), second._actor.parameters(), strict=True)
    )


@pytest.mark.unit
def test_round_trip_restores_six_networks_three_optimizers_streams_and_counter(tmp_path) -> None:
    trained = _trained()
    networks_before = {n: copy.deepcopy(m.state_dict()) for n, m in trained._networks().items()}
    optimizers_before = {n: copy.deepcopy(o.state_dict()) for n, o in trained._optimizers().items()}
    torch_rng_before = torch.get_rng_state().clone()
    python_random_before = random.getstate()
    numpy_before = copy.deepcopy(trained._rng.bit_generator.state)
    counter_before = trained._gradient_step_count

    assert set(networks_before) == {"actor", "critic", "actor_target", "critic_target", "critic_2", "critic_2_target"}
    assert set(optimizers_before) == {"actor", "critic", "critic_2"}
    for name, state in optimizers_before.items():
        assert state["state"], f"{name} optimizer never stepped"
    assert counter_before > 0

    trained.save(tmp_path)

    fresh = _fresh()
    assert fresh._gradient_step_count == 0
    fresh.load(tmp_path)

    for name, module in fresh._networks().items():
        for key, value in networks_before[name].items():
            assert torch.equal(module.state_dict()[key], value), f"{name}.{key} diverged"
    for name, optimizer in fresh._optimizers().items():
        after, before = optimizer.state_dict(), optimizers_before[name]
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
    assert fresh._gradient_step_count == counter_before
    assert fresh._step_count == trained._step_count


@pytest.mark.unit
def test_the_saved_payload_names_td3_and_carries_the_counter(tmp_path) -> None:
    trained = _trained()
    trained.save(tmp_path)
    data = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    assert data["model_name"] == "td3"
    assert data["gradient_step_count"] == trained._gradient_step_count
    assert {"critic_2", "critic_2_target"} <= set(data["networks_b64"])
    assert "critic_2" in data["optimizer_state_b64"]


@pytest.mark.unit
def test_a_resumed_run_takes_its_actor_step_on_the_same_gradient_step_as_an_uninterrupted_one(tmp_path) -> None:
    """The buffer is not checkpointed, so it is copied across; everything else must continue identically."""
    # Odd counter at save time: the NEXT gradient step is the delayed one only if the phase survived.
    trained = _fresh()
    trained.run_epoch(train_mode=True)
    assert trained._gradient_step_count % 2 == 1
    trained.save(tmp_path)

    resumed = _fresh()
    resumed.load(tmp_path)
    resumed._replay_buffer.buffer.extend(trained._replay_buffer.buffer)
    assert resumed._gradient_step_count == trained._gradient_step_count

    batch = trained._replay_buffer.sample(8)
    torch_state = torch.get_rng_state().clone()
    actor_before = [p.detach().clone() for p in trained._actor.parameters()]
    trained._update(batch)
    torch.set_rng_state(torch_state)
    resumed._update(batch)

    assert any(not torch.equal(b, a) for b, a in zip(actor_before, trained._actor.parameters(), strict=True))
    for name, module in trained._networks().items():
        for key, value in module.state_dict().items():
            assert torch.equal(resumed._networks()[name].state_dict()[key], value), f"{name}.{key} diverged"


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
def test_a_ddpg_checkpoint_is_refused(tmp_path) -> None:
    """SC-006: otherwise it would load with a randomly initialised second critic."""
    ddpg = _fresh(DDPGModel)
    for _ in range(2):
        ddpg.run_epoch(train_mode=True)
    ddpg.save(tmp_path)

    td3 = _fresh()
    with pytest.raises(ValueError, match="ddpg"):
        td3.load(tmp_path)


@pytest.mark.unit
def test_a_ddpg_payload_without_a_model_name_is_refused_for_its_missing_critic(tmp_path) -> None:
    ddpg = _fresh(DDPGModel)
    data = ddpg._export()
    assert "model_name" not in data
    with pytest.raises(ValueError, match="critic_2"):
        _fresh().load_from_dict(data)


@pytest.mark.unit
def test_a_td3_payload_missing_critic_2_is_refused(tmp_path) -> None:
    trained = _trained(epochs=2)
    trained.save(tmp_path)
    data = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))
    del data["networks_b64"]["critic_2"]
    (tmp_path / "model.json").write_text(json.dumps(data), encoding="utf-8")

    with pytest.raises(ValueError, match="critic_2"):
        _fresh().load(tmp_path)
