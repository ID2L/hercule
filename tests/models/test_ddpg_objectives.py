"""DDPG's objectives, pinned against hand-computed values.

Each wrong form (bootstrapping from the live networks, masking on truncation, the
actor step leaking onto the critic, smoothing on the wrong clock) still trains.
"""

import copy

import gymnasium as gym
import numpy as np
import pytest
import torch

from hercule.models.ddpg import DDPGModel


def _configured(**overrides) -> DDPGModel:
    model = DDPGModel()
    env = gym.make("Pendulum-v1")
    assert model.configure(env, {"seed": 3, "learning_starts": 0, "batch_size": 4, **overrides})
    model.env = env
    return model


def _constant_networks(model: DDPGModel, *, live_value: float, target_value: float, target_action: float) -> None:
    """Make every network's output a known constant.

    Critics: zero all weights and set the final bias, so Q(s, a) == bias.
    Actors: zero all weights and set the head bias to `atanh(action)`, so mu(s) == action.
    """
    for critic, value in ((model._critic, live_value), (model._critic_target, target_value)):
        with torch.no_grad():
            for parameter in critic.parameters():
                parameter.zero_()
            critic.head[2].bias.fill_(value)
    for actor in (model._actor, model._actor_target):
        with torch.no_grad():
            for parameter in actor.parameters():
                parameter.zero_()
            actor.head.bias.fill_(float(np.arctanh(target_action)))


def _batch(model: DDPGModel, terminated: list[bool], truncated: list[bool], reward: float = 1.0) -> list:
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


def _target_for(model: DDPGModel, batch: list) -> torch.Tensor:
    observations = model._as_network_input(np.array([ns for _, _, _, ns, _, _ in batch]))
    rewards = torch.as_tensor(np.array([r for _, _, r, _, _, _ in batch], dtype=np.float32))
    terminated = torch.as_tensor(np.array([t for _, _, _, _, t, _ in batch], dtype=np.float32))
    return model._learning_target(rewards, observations, terminated, model.get_hyperparameters().discount_factor)


@pytest.mark.unit
def test_target_is_reward_plus_discounted_delayed_value_with_hand_computed_numbers() -> None:
    model = _configured(discount_factor=0.9)
    _constant_networks(model, live_value=100.0, target_value=5.0, target_action=0.5)
    batch = _batch(model, terminated=[False, False], truncated=[False, False], reward=2.0)

    target = _target_for(model, batch)

    # 2.0 + 0.9 * 5.0 == 6.5, from the DELAYED critic's constant output (live says 100).
    assert torch.allclose(target, torch.full((2,), 6.5))


@pytest.mark.unit
def test_terminated_zeroes_the_bootstrap_and_truncated_does_not() -> None:
    model = _configured(discount_factor=0.9)
    _constant_networks(model, live_value=100.0, target_value=5.0, target_action=0.5)
    batch = _batch(
        model,
        terminated=[True, False, False, False],
        truncated=[False, True, False, True],
        reward=2.0,
    )

    target = _target_for(model, batch)

    assert float(target[0]) == pytest.approx(2.0), "a terminated successor must contribute no bootstrap"
    assert float(target[1]) == pytest.approx(6.5), "a truncated successor still has value and must bootstrap"
    assert float(target[2]) == pytest.approx(6.5)
    assert float(target[3]) == pytest.approx(6.5)


@pytest.mark.unit
def test_target_uses_the_delayed_actor_action_not_the_live_one() -> None:
    """The delayed critic is evaluated at the DELAYED actor's action.

    A critic whose output is its action input makes the action visible in the value.
    """
    model = _configured(discount_factor=1.0)
    _constant_networks(model, live_value=0.0, target_value=0.0, target_action=0.5)
    # Delayed critic: Q(s, a) = a (weights from the action input onto the output).
    with torch.no_grad():
        model._critic_target.head[0].weight.zero_()
        model._critic_target.head[0].bias.fill_(1.0)  # hidden relu(1) == 1 for every unit
        model._critic_target.head[2].weight.zero_()
        model._critic_target.head[0].weight[0, -1] = 1.0  # unit 0 reads the action
        model._critic_target.head[0].bias[0] = 0.0
        model._critic_target.head[2].weight[0, 0] = 1.0  # output = hidden[0] = relu(action)
        model._critic_target.head[2].bias.fill_(0.0)
        # Live actor says something very different from the delayed one.
        model._actor.head.bias.fill_(float(np.arctanh(-0.9)))
    batch = _batch(model, terminated=[False], truncated=[False], reward=0.0)

    target = _target_for(model, batch)

    assert float(target[0]) == pytest.approx(0.5, abs=1e-5)


@pytest.mark.unit
def test_changing_live_weights_does_not_change_the_target() -> None:
    model = _configured()
    batch = _batch(model, terminated=[False] * 4, truncated=[False] * 4)
    before = _target_for(model, batch)

    with torch.no_grad():
        for network in (model._actor, model._critic):
            for parameter in network.parameters():
                parameter.add_(1.0)

    assert torch.equal(_target_for(model, batch), before)


@pytest.mark.unit
def test_the_target_carries_no_gradient() -> None:
    model = _configured()
    batch = _batch(model, terminated=[False] * 4, truncated=[False] * 4)
    assert _target_for(model, batch).requires_grad is False


@pytest.mark.unit
def test_critic_regresses_at_the_stored_action() -> None:
    """Critic loss is MSE between Q(s, a_stored) and the target, not Q(s, mu(s))."""
    model = _configured()
    batch = _batch(model, terminated=[False] * 4, truncated=[False] * 4)
    observations = model._as_network_input(np.array([s for s, *_ in batch]))
    actions = torch.as_tensor(np.array([a for _, a, *_ in batch], dtype=np.float32))
    target = _target_for(model, batch)

    expected_loss = torch.nn.functional.mse_loss(model._critic(observations, actions), target)
    policy_loss = torch.nn.functional.mse_loss(model._critic(observations, model._actor(observations)), target)
    assert float(expected_loss) != pytest.approx(float(policy_loss))

    reference = copy.deepcopy(model._critic)
    reference_optimizer = torch.optim.Adam(reference.parameters(), lr=model.get_hyperparameters().critic_learning_rate)
    reference_optimizer.zero_grad()
    torch.nn.functional.mse_loss(reference(observations, actions), target).backward()
    reference_optimizer.step()

    model._update_critic(observations, actions, target)

    for live, expected in zip(model._critic.parameters(), reference.parameters(), strict=True):
        assert torch.allclose(live, expected)


@pytest.mark.unit
def test_actor_update_moves_the_actor_and_leaves_the_critic_untouched() -> None:
    model = _configured()
    batch = _batch(model, terminated=[False] * 4, truncated=[False] * 4)
    observations = model._as_network_input(np.array([s for s, *_ in batch]))

    actor_before = [p.detach().clone() for p in model._actor.parameters()]
    critic_before = [p.detach().clone() for p in model._critic.parameters()]

    model._update_actor(observations)

    assert any(not torch.equal(b, a) for b, a in zip(actor_before, model._actor.parameters(), strict=True))
    for before, after in zip(critic_before, model._critic.parameters(), strict=True):
        assert torch.equal(before, after), "the actor objective changed the critic's weights"
        assert after.grad is None, "the actor objective deposited a gradient on the critic"
        assert after.requires_grad is True, "the critic must be unfrozen again afterwards"


@pytest.mark.unit
def test_actor_objective_deposits_no_gradient_even_if_critic_had_a_stale_one() -> None:
    """Freezing, not zeroing: a fresh backward through a frozen critic touches nothing."""
    model = _configured()
    batch = _batch(model, terminated=[False] * 4, truncated=[False] * 4)
    observations = model._as_network_input(np.array([s for s, *_ in batch]))
    model._update_actor(observations)
    assert all(p.grad is None for p in model._critic.parameters())
    assert all(p.grad is None for p in model._critic_target.parameters())
    assert all(p.grad is None for p in model._actor_target.parameters())


@pytest.mark.unit
def test_polyak_is_exactly_the_convex_combination() -> None:
    model = _configured()
    # Make live and delayed differ.
    with torch.no_grad():
        for live, _ in model._target_pairs():
            for parameter in live.parameters():
                parameter.add_(torch.randn_like(parameter))
    old = [[p.detach().clone() for p in delayed.parameters()] for _, delayed in model._target_pairs()]
    live_values = [[p.detach().clone() for p in live.parameters()] for live, _ in model._target_pairs()]

    tau = 0.3
    model._polyak_update(tau)

    for (_, delayed), old_params, live_params in zip(model._target_pairs(), old, live_values, strict=True):
        for new, o, lv in zip(delayed.parameters(), old_params, live_params, strict=True):
            expected = (1.0 - tau) * o + tau * lv
            assert torch.allclose(new, expected, atol=1e-6)
            assert not torch.equal(new, lv), "smoothing must not collapse into a hard copy"
            assert not torch.equal(new, o)


@pytest.mark.unit
def test_both_pairs_are_smoothed_in_a_gradient_step() -> None:
    model = _configured()
    batch = _batch(model, terminated=[False] * 4, truncated=[False] * 4)
    before = {n: [p.detach().clone() for p in net.parameters()] for n, net in model._networks().items()}

    model._update(batch)

    for name in ("actor_target", "critic_target"):
        assert any(
            not torch.equal(b, a) for b, a in zip(before[name], model._networks()[name].parameters(), strict=True)
        ), f"{name} was not smoothed"
    for network in (model._actor_target, model._critic_target):
        assert all(not p.requires_grad and p.grad is None for p in network.parameters())


@pytest.mark.unit
def test_smoothing_happens_once_per_gradient_step_not_per_environment_step() -> None:
    """With step_modulo=3, gradient steps are a third of environment steps; smoothing follows them."""
    model = _configured(step_modulo=3, batch_size=2)
    smoothing_calls: list[float] = []
    gradient_steps: list[int] = []
    original_polyak = model._polyak_update
    original_update = model._update

    def counting_polyak(tau: float) -> None:
        smoothing_calls.append(tau)
        original_polyak(tau)

    def counting_update(batch: list) -> None:
        gradient_steps.append(len(batch))
        original_update(batch)

    model._polyak_update = counting_polyak  # type: ignore[method-assign]
    model._update = counting_update  # type: ignore[method-assign]

    while model._step_count < 30:
        model.run_epoch(train_mode=True)

    assert gradient_steps, "no gradient step ran"
    assert len(smoothing_calls) == len(gradient_steps), "smoothing must run exactly once per gradient step"
    assert len(gradient_steps) < model._step_count / 2, "gradient steps must be sparser than environment steps"
    assert all(tau == model.get_hyperparameters().tau for tau in smoothing_calls)


@pytest.mark.unit
def test_the_ancestor_hard_copy_hook_is_never_used() -> None:
    """DDPG's targets move only by smoothing: no interval means no hard copy."""
    model = _configured()
    assert model._target_sync_interval() is None
