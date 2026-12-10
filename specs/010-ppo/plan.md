# Implementation Plan: PPO and the on-policy ancestor

**Branch**: `010-ppo` (worked on `claude/funny-dhawan-cfab29`) | **Spec**: [spec.md](./spec.md) |
**Research**: [research.md](./research.md)

## Summary

Three steps, each landing as its own commit:

1. Extract `EpisodicModelBase` from `OffPolicyReplayModel` (pure move, bit-identical behaviour).
2. Add `OnPolicyRolloutModel` (rollout buffer, GAE, reward scaler, rollout loop, checkpoint).
3. Add `PPOModel`, its tests and `experiments/ppo_pendulum.yaml`; measure the Pendulum bar.

No new dependency.

## Step 1: `EpisodicModelBase` (`src/hercule/models/episodic.py`)

A plain module, not a sub-package, so model discovery (which scans `models/*/`) never sees it;
the abstract classes would be skipped anyway, but there is nothing to scan.

Moved verbatim from `off_policy/__init__.py` (code and comments): the private attributes
`_action_space`, `_observation_space`, `_device`, `_step_count`, `_epoch_count`, `_frames`,
`_predict_frames`, `_stacked_observation_shape`, the four rescaling attributes, `_action_low`,
`_action_high`, `_rng`, `_needs_seeded_reset`; the methods `_cache_action_bounds`,
`_build_observation_pipeline`, `_rebuild_from_spaces`, `_single_frame_shape`,
`_observation_rescaling`, `begin_episode`, `_to_frame`, `_stack`, `_prime`, `_rescaling_operand`,
`_as_network_input`, `to_env_action`, `to_policy_action`, `act`, `predict`; the abstract hooks
`_build_networks`, `_build_optimizers`, `_select_action`, `_networks`, `_optimizers`; the defaults
`_extra_state`, `_load_extra_state`, `_migrate_parameter_keys`; and the checkpoint core
`_encode_state_dict`, `_decode_state_dict`, `_export`, `_import`, `_import_networks`,
`_import_optimizers`, `_import_rng`.

Three small seams, each behaviour-identical:

- `configure()` in the base does everything up to and including `_build_optimizers()` plus the
  counter reset; `OffPolicyReplayModel.configure()` calls it and then creates the replay buffer
  (which draws from no random stream, so its position does not matter).
- `_reset_environment(env)` in the base holds the "seed only the first reset of a fresh run"
  block; both families' `run_epoch` call it.
- `_import()` in the base handles the `networks_b64` payload and calls a new hook
  `_import_unversioned(model_data)` (no-op by default) when that key is absent;
  `OffPolicyReplayModel` overrides it with the legacy `q_network_state_dict` branch. The order
  (`_load_extra_state`, networks, optimizers, RNG, counters) is unchanged.

`_CHECKPOINT_FORMAT_VERSION` is declared per family: 3 on `OffPolicyReplayModel`, 1 on
`OnPolicyRolloutModel`. `_update` stays abstract per family (different signatures).

`OffPolicyReplayModel` keeps `_replay_buffer`, `configure` (override), `run_epoch`, `_update`,
`_ready_to_update`, `_on_training_step`, `_target_pairs`, `_target_sync_interval`,
`_sync_targets`, `_import_unversioned` (legacy), `_import_legacy`, `_load_legacy_networks`.
`off_policy/__init__.py` still exports `Encoder`, `ExperienceReplayBuffer`,
`OffPolicyReplayModel`, so no import elsewhere changes.

**Gate**: a golden script (kept in the session scratchpad, not committed) trains DQN on CartPole,
SAC and DDPG on Pendulum and SAC with `frame_stack` 2 for a few episodes from a fixed seed,
saves, reloads and trains again, and dumps hashes of every tensor, optimizer state and RNG state
plus rewards and checkpoint keys. Its output on the parent commit and on the refactor must be
identical. The TD3 branch (`specs/009-td3`) does not modify `off_policy/`, so the move does not
conflict with it.

## Step 2: `OnPolicyRolloutModel` (`src/hercule/models/on_policy/__init__.py`)

- `RolloutBuffer`: preallocated-free lists, converted on `batch()` to arrays shaped
  `(n_steps, ...)`: observations, stored actions, log-probabilities, values, scaled rewards,
  bootstrap values, episode ends. `n_envs = 1` is implicit; GAE works along axis 0 only, so an
  extra env axis is additive later.
- `compute_gae(rewards, values, bootstrap_values, episode_ends, gamma, gae_lambda)`: a pure
  function (unit-testable on hand data) returning `(advantages, returns)`.
- `RewardScaler`: running return, Welford mean/var/count (count starts at 1e-4, var at 1), reset
  of the running return at any episode end, `scale(r) = r / sqrt(var + 1e-8)`;
  `state_dict()`/`load_state_dict()` for the checkpoint. Identical to the calibration prototype.
- `run_epoch(train_mode)`: research.md D1 call sequence. In training it calls
  `_policy_step(obs) -> (env_action, stored_action, log_prob, value)`, steps the env, scales the
  reward, computes `bootstrap = 0 if terminated else _value(next_obs)`, appends, increments
  `_step_count`, and when the buffer is full computes GAE, calls `_update(batch)`, clears, and
  increments `_update_count`. In evaluation it calls `_select_action(obs, training=False)` only.
- Hooks: `_policy_step`, `_value`, `_update(batch: RolloutBatch) -> dict[str, float]` abstract;
  `_rollout_full()` defaults to `len(buffer) >= n_steps`.
- Checkpoint: `_extra_state()` adds `update_count`, `reward_scaler`, `frame_stack`,
  `observation_shape`; `_load_extra_state()` restores them and rebuilds the networks first if the
  saved `frame_stack` differs (as SAC does). `_import()` clears the rollout.

## Step 3: `PPOModel` (`src/hercule/models/ppo/__init__.py`)

- `PPOActor(nn.Module)`: `Encoder`, `mean_head = nn.Linear(features, d)`, `log_std =
  nn.Parameter(full(d, log_std_init))`. `log_prob(obs, z)` and `deterministic(obs)`.
- `PPOCritic(nn.Module)`: `Encoder`, `value_head = nn.Linear(features, 1)`.
- `_build_networks()`: actor then critic, then the orthogonal re-init of the two heads (an RNG
  draw, so part of the seeded order).
- `_build_optimizers()`: one Adam, `eps=1e-5`, over `actor.parameters()` then
  `critic.parameters()`; `_optimizers()` returns `{"ppo": ...}`.
- `_policy_step`: `z = mean + std * torch.randn_like(mean)` (torch stream), log-prob, value.
- `_update`: research.md / FR-015, mirroring the calibration prototype line by line (the bar's
  only evidence is that recipe). The minibatch permutation uses `torch.randperm` (torch stream).
- Diagnostics returned and logged at `DEBUG` per update: `approx_kl`, `clip_fraction`,
  `policy_loss`, `value_loss`, `explained_variance`, `log_std` (mean), `saturation_fraction`
  (`|mean| > 2`), `reward_scale`.

## Constitution check

`OffPolicyReplayModel` (registry entry) changes ancestry; its API is unchanged. Two new abstract
intermediates with lifecycle contracts are added. MINOR amendment 1.3.0 → 1.4.0: registry entries
for `EpisodicModelBase` and `OnPolicyRolloutModel`, `AGENTS.md` table and extension-point section
updated. See spec.md "Constitution Impact".

## Testing

`pytest` (run with `uv run --python 3.10`), markers `unit` / `slow`. New files:
`tests/models/test_on_policy_gae.py`, `test_ppo_structure.py`, `test_ppo_objectives.py`,
`test_ppo_persistence.py`, `test_ppo_determinism.py`; the bar goes into
`test_training_bars.py` as a `slow` test (median of seeds 0/1/2).

## Experiment

`experiments/ppo_pendulum.yaml`, seed sweep `[0, 1, 2]`, 1000 episodes, 20 test episodes. Run
through `hercule learn`; read `testing_metrics` from each run's `run_info.json`; record in
spec.md "Measured results".
