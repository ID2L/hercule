"""TD3's objectives, pinned against hand-computed values.

Each wrong form (live networks in the target, one critic, no clipping, the actor on
the wrong clock, the actor leaking onto a critic) still trains.
"""

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models.td3 import TD3Model


def _configured(**overrides) -> TD3Model:
    model = TD3Model()
    env = gym.make("Pendulum-v1")
    assert model.configure(env, {"seed": 3, "learning_starts": 0, "batch_size": 4, **overrides})
    model.env = env
    return model


def _set_critic_constant(critic, value: float) -> None:
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.head[2].bias.fill_(value)


def _set_actor_constant(actor, action: float) -> None:
    with torch.no_grad():
        for parameter in actor.parameters():
            parameter.zero_()
        actor.head.bias.fill_(float(np.arctanh(action)))


def _constant_networks(
    model: TD3Model,
    *,
    q1_target: float,
    q2_target: float,
    target_action: float = 0.5,
    live_value: float = 100.0,
) -> None:
    _set_critic_constant(model._critic, live_value)
    _set_critic_constant(model._critic_2, live_value)
    _set_critic_constant(model._critic_target, q1_target)
    _set_critic_constant(model._critic_2_target, q2_target)
    _set_actor_constant(model._actor, 0.9)
    _set_actor_constant(model._actor_target, target_action)


def _batch(terminated: list[bool], truncated: list[bool], reward: float = 1.0) -> list:
    rng = np.random.default_rng(0)
    return [
        (
            rng.uniform(-1, 1, size=3).astype(np.float32),
            rng.uniform(-1, 1, size=1).astype(np.float32),
            reward,
            rng.uniform(-1, 1, size=3).astype(np.float32),
            term,
            trunc,
        )
        for term, trunc in zip(terminated, truncated, strict=True)
    ]


def _target_for(model: TD3Model, batch: list) -> torch.Tensor:
    observations = model._as_network_input(np.array([ns for _, _, _, ns, _, _ in batch]))
    rewards = torch.as_tensor(np.array([r for _, _, r, _, _, _ in batch], dtype=np.float32))
    terminated = torch.as_tensor(np.array([t for _, _, _, _, t, _ in batch], dtype=np.float32))
    return model._learning_target(rewards, observations, terminated, model.get_hyperparameters().discount_factor)


def _make_critic_read_action(critic, scale: float = 1.0) -> None:
    """Make `critic(s, a) == scale * relu(a_0)`, so the evaluated action shows in the value."""
    with torch.no_grad():
        for parameter in critic.parameters():
            parameter.zero_()
        critic.head[0].weight[0, -1] = 1.0
        critic.head[2].weight[0, 0] = scale


@pytest.mark.unit
def test_target_takes_the_smaller_delayed_critic_both_ways() -> None:
    for q1, q2 in ((5.0, 8.0), (8.0, 5.0)):
        model = _configured(discount_factor=0.9, target_policy_noise=0.0)
        _constant_networks(model, q1_target=q1, q2_target=q2)
        target = _target_for(model, _batch([False, False], [False, False], reward=2.0))
        # 2.0 + 0.9 * min(5, 8) == 6.5, whichever critic holds the minimum.
        assert torch.allclose(target, torch.full((2,), 6.5)), (q1, q2)


@pytest.mark.unit
def test_target_ignores_the_live_networks() -> None:
    model = _configured(discount_factor=0.9)
    _constant_networks(model, q1_target=5.0, q2_target=6.0, live_value=100.0)
    batch = _batch([False] * 4, [False] * 4)
    torch.manual_seed(0)
    before = _target_for(model, batch)

    with torch.no_grad():
        for network in (model._actor, model._critic, model._critic_2):
            for parameter in network.parameters():
                parameter.add_(1.0)
    torch.manual_seed(0)

    assert torch.equal(_target_for(model, batch), before)
    assert _target_for(model, batch).requires_grad is False


@pytest.mark.unit
def test_terminated_zeroes_the_bootstrap_and_truncated_does_not() -> None:
    model = _configured(discount_factor=0.9, target_policy_noise=0.0)
    _constant_networks(model, q1_target=5.0, q2_target=7.0)
    target = _target_for(
        model,
        _batch([True, False, False, False], [False, True, False, True], reward=2.0),
    )
    assert float(target[0]) == pytest.approx(2.0)
    for index in (1, 2, 3):
        assert float(target[index]) == pytest.approx(6.5)


@pytest.mark.unit
def test_smoothing_noise_is_clipped_and_the_action_is_confined_to_the_unit_cube() -> None:
    """Huge sigma: noise saturates at +/-c, so a = clamp(0.9 + noise) lies in [0.4, 1.0]."""
    model = _configured(discount_factor=1.0, target_policy_noise=1000.0, target_noise_clip=0.5)
    _constant_networks(model, q1_target=0.0, q2_target=0.0, target_action=0.9)
    _make_critic_read_action(model._critic_target)
    _make_critic_read_action(model._critic_2_target)
    batch = _batch([False] * 256, [False] * 256, reward=0.0)

    target = _target_for(model, batch)

    assert float(target.min()) >= 0.4 - 1e-5
    assert float(target.max()) <= 1.0 + 1e-5
    # With sigma this large the noise sits on its clip bounds almost surely.
    assert float(target.max()) == pytest.approx(1.0, abs=1e-5)
    assert float(target.min()) == pytest.approx(0.4, abs=1e-5)


@pytest.mark.unit
def test_zero_target_noise_draws_nothing_from_the_torch_stream() -> None:
    model = _configured(target_policy_noise=0.0)
    batch = _batch([False] * 4, [False] * 4)
    state = torch.get_rng_state().clone()
    _target_for(model, batch)
    assert torch.equal(torch.get_rng_state(), state)


@pytest.mark.unit
def test_positive_target_noise_consumes_the_torch_stream() -> None:
    model = _configured(target_policy_noise=0.2)
    batch = _batch([False] * 4, [False] * 4)
    state = torch.get_rng_state().clone()
    _target_for(model, batch)
    assert not torch.equal(torch.get_rng_state(), state)


@pytest.mark.unit
def test_ablated_target_equals_an_independent_hand_computation() -> None:
    """FR-011: with no smoothing the target is r + gamma * (1 - done) * min(Q1', Q2')(s', mu'(s'))."""
    model = _configured(policy_delay=1, target_policy_noise=0.0, discount_factor=0.95)
    batch = _batch([False, True, False, False], [False, False, True, False], reward=0.7)
    next_states = torch.as_tensor(np.array([ns for _, _, _, ns, _, _ in batch]))
    observations = model._as_network_input(next_states.numpy())
    with torch.no_grad():
        a = model._actor_target(observations)
        q1 = model._critic_target(observations, a)
        q2 = model._critic_2_target(observations, a)
    expected = torch.tensor([0.7 + 0.95 * float(min(x, y)) for x, y in zip(q1, q2, strict=True)])
    expected[1] = 0.7  # the terminated transition

    assert torch.allclose(_target_for(model, batch), expected, atol=1e-6)
    assert not torch.equal(q1, q2), "the two critics must be independent for this test to bite"


# ------------------------------------------------------------------------ delay


def _snapshot(model: TD3Model) -> dict[str, list[torch.Tensor]]:
    return {n: [p.detach().clone() for p in net.parameters()] for n, net in model._networks().items()}


def _moved(before: dict, model: TD3Model, name: str) -> bool:
    return any(not torch.equal(b, a) for b, a in zip(before[name], model._networks()[name].parameters(), strict=True))


@pytest.mark.unit
def test_actor_and_delayed_copies_move_only_every_policy_delay_steps() -> None:
    model = _configured(policy_delay=2)
    batch = _batch([False] * 4, [False] * 4)

    before = _snapshot(model)
    model._update(batch)
    for name in ("actor", "actor_target", "critic_target", "critic_2_target"):
        assert not _moved(before, model, name), f"{name} moved on a non-delayed step"
    for name in ("critic", "critic_2"):
        assert _moved(before, model, name), f"{name} did not learn"

    before = _snapshot(model)
    model._update(batch)
    for name in ("actor", "actor_target", "critic_target", "critic_2_target", "critic", "critic_2"):
        assert _moved(before, model, name), f"{name} did not move on the delayed step"


@pytest.mark.unit
def test_with_policy_delay_three_the_actor_moves_only_on_steps_three_and_six() -> None:
    model = _configured(policy_delay=3)
    batch = _batch([False] * 4, [False] * 4)
    moves = []
    for _ in range(6):
        before = _snapshot(model)
        model._update(batch)
        moves.append(_moved(before, model, "actor"))
    assert moves == [False, False, True, False, False, True]
    assert model._gradient_step_count == 6


@pytest.mark.unit
def test_policy_delay_one_steps_the_actor_every_time() -> None:
    model = _configured(policy_delay=1)
    batch = _batch([False] * 4, [False] * 4)
    for _ in range(3):
        before = _snapshot(model)
        model._update(batch)
        assert _moved(before, model, "actor")


# ------------------------------------------------------------ actor objective


@pytest.mark.unit
def test_actor_objective_deposits_no_gradient_and_does_not_touch_either_critic() -> None:
    model = _configured()
    batch = _batch([False] * 4, [False] * 4)
    # Give both critics optimizer state first, so "unchanged" is a real statement.
    model._update(batch)
    observations = model._as_network_input(np.array([s for s, *_ in batch]))
    for critic in (model._critic, model._critic_2):
        critic.zero_grad(set_to_none=True)

    critic_before = [p.detach().clone() for p in model._critic.parameters()]
    critic_2_before = [p.detach().clone() for p in model._critic_2.parameters()]
    optimizer_2_before = {
        k: {kk: vv.clone() if isinstance(vv, torch.Tensor) else vv for kk, vv in v.items()}
        for k, v in model._critic_2_optimizer.state_dict()["state"].items()
    }

    model._update_actor(observations)

    for before, after in zip(critic_before, model._critic.parameters(), strict=True):
        assert torch.equal(before, after) and after.grad is None and after.requires_grad
    for before, after in zip(critic_2_before, model._critic_2.parameters(), strict=True):
        assert torch.equal(before, after) and after.grad is None
    after_state = model._critic_2_optimizer.state_dict()["state"]
    assert set(after_state) == set(optimizer_2_before)
    for param_id, buffers in optimizer_2_before.items():
        for key, value in buffers.items():
            if isinstance(value, torch.Tensor):
                assert torch.equal(after_state[param_id][key], value)
            else:
                assert after_state[param_id][key] == value


@pytest.mark.unit
def test_both_critics_regress_to_the_same_target_with_their_own_optimizer() -> None:
    model = _configured()
    batch = _batch([False] * 4, [False] * 4)
    observations = model._as_network_input(np.array([s for s, *_ in batch]))
    actions = torch.as_tensor(np.array([a for _, a, *_ in batch], dtype=np.float32))
    target = torch.full((4,), 3.0)

    critic_before = [p.detach().clone() for p in model._critic.parameters()]
    model._update_critic_2(observations, actions, target)

    for before, after in zip(critic_before, model._critic.parameters(), strict=True):
        assert torch.equal(before, after), "critic 2's update moved critic 1"
    assert model._critic_2_optimizer.state_dict()["state"]
    assert not model._critic_optimizer.state_dict()["state"]
