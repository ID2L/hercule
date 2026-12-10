"""GAE, reward scaling and rollout storage, checked against hand arithmetic."""

import numpy as np
import pytest

from hercule.models.on_policy import RewardScaler, RolloutBuffer, compute_gae


GAMMA = 0.9
LAM = 0.5


@pytest.mark.unit
def test_truncated_step_bootstraps_but_cuts_the_trace() -> None:
    """Row 1 is a truncation mid-rollout: delta uses gamma*V(final), no flow from row 2."""
    rewards = np.array([1.0, 2.0, 4.0])
    values = np.array([0.5, 1.0, 2.0])
    bootstrap = np.array([1.0, 3.0, 5.0])  # row 1: V(s_T)=3 (truncation), row 2: rollout cut V(s_3)=5
    ends = np.array([0.0, 1.0, 0.0])

    adv, ret = compute_gae(rewards, values, bootstrap, ends, GAMMA, LAM)

    delta2 = 4.0 + 0.9 * 5.0 - 2.0  # 6.5
    delta1 = 2.0 + 0.9 * 3.0 - 1.0  # 3.7, trace cut: nothing from row 2
    delta0 = 1.0 + 0.9 * 1.0 - 0.5  # 1.4
    adv0 = delta0 + 0.9 * 0.5 * (1.0 - 0.0) * delta1  # 1.4 + 0.45*3.7 = 3.065
    np.testing.assert_allclose(adv, [adv0, delta1, delta2], atol=1e-6)
    np.testing.assert_allclose(adv0, 3.065, atol=1e-6)
    np.testing.assert_allclose(ret, adv + values, atol=1e-6)


@pytest.mark.unit
def test_terminated_step_has_no_bootstrap() -> None:
    """On termination bootstrap is 0, so delta = r - V."""
    adv, _ = compute_gae(np.array([3.0]), np.array([1.25]), np.array([0.0]), np.array([1.0]), GAMMA, LAM)
    np.testing.assert_allclose(adv, [3.0 - 1.25], atol=1e-6)


@pytest.mark.unit
def test_last_row_rollout_cut_uses_next_state_value() -> None:
    """The last row is not an episode end: delta bootstraps from V(s_{t+1}), A = delta."""
    adv, _ = compute_gae(
        np.array([1.0, 2.0]), np.array([0.0, 1.0]), np.array([0.5, 4.0]), np.array([0.0, 0.0]), GAMMA, LAM
    )
    delta1 = 2.0 + 0.9 * 4.0 - 1.0  # 4.6
    delta0 = 1.0 + 0.9 * 0.5 - 0.0  # 1.45
    np.testing.assert_allclose(adv, [delta0 + 0.9 * 0.5 * delta1, delta1], atol=1e-6)
    np.testing.assert_allclose(adv[0], 1.45 + 0.45 * 4.6, atol=1e-6)


@pytest.mark.unit
def test_reward_scaler_two_episode_hand_computation() -> None:
    """Welford update from (mean 0, var 1, count 1e-4); the running return resets at an end."""
    scaler = RewardScaler(gamma=0.5)
    count0 = 1e-4

    # Step 1: R = 2
    out1 = scaler.scale(2.0, episode_end=False)
    d = 2.0 - 0.0
    tot = count0 + 1
    mean1 = d / tot
    var1 = (1.0 * count0 + d * d * count0 / tot) / tot
    np.testing.assert_allclose(out1, 2.0 / np.sqrt(var1 + 1e-8), rtol=1e-9)

    # Step 2 ends the episode: R = 2*0.5 + 2 = 3
    out2 = scaler.scale(2.0, episode_end=True)
    d = 3.0 - mean1
    tot2 = tot + 1
    mean2 = mean1 + d / tot2
    var2 = (var1 * tot + d * d * tot / tot2) / tot2
    np.testing.assert_allclose(out2, 2.0 / np.sqrt(var2 + 1e-8), rtol=1e-9)
    assert scaler.running_return == 0.0  # reset

    # Step 3, new episode: R = 1 (no carry-over from the previous episode)
    scaler.scale(1.0, episode_end=False)
    assert scaler.running_return == 1.0
    np.testing.assert_allclose(scaler.count, count0 + 3)
    assert scaler.mean != mean2

    state = scaler.state_dict()
    assert set(state) == {"return", "mean", "var", "count"}
    assert all(type(v) is float for v in state.values())
    other = RewardScaler(gamma=0.5)
    other.load_state_dict(state)
    assert other.state_dict() == state
    assert other.std == scaler.std


@pytest.mark.unit
def test_rollout_buffer_add_arrays_clear() -> None:
    buffer = RolloutBuffer()
    obs = np.array([1.0, 2.0], dtype=np.float32)
    buffer.add(obs, np.array([0.1]), -0.5, 0.25, 1.0, 0.75, False)
    obs[0] = 99.0  # must not alias
    buffer.add(np.array([3.0, 4.0], dtype=np.float32), np.array([0.2]), -0.6, 0.5, 2.0, 0.0, True)
    assert len(buffer) == 2

    data = buffer.arrays()
    assert data["observations"].shape == (2, 2)
    assert data["observations"][0, 0] == 1.0
    assert data["stored_actions"].shape == (2, 1)
    np.testing.assert_allclose(data["log_probs"], [-0.5, -0.6])
    np.testing.assert_allclose(data["values"], [0.25, 0.5])
    np.testing.assert_allclose(data["rewards"], [1.0, 2.0])
    np.testing.assert_allclose(data["bootstrap_values"], [0.75, 0.0])
    np.testing.assert_allclose(data["episode_ends"], [0.0, 1.0])

    buffer.clear()
    assert len(buffer) == 0
