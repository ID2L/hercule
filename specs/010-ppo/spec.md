# Feature Specification: PPO and the on-policy ancestor

**Feature Branch**: `010-ppo`
**Status**: Draft
**Input**: Phase 3 of `specs/ROADMAP-continuous-actions.md`, PPO part. Research and decisions
validated by the user in crash-and-learn `docs/notes/ppo-research.md` (ticket ID2-383), copied in
condensed form into [research.md](./research.md). Linear: ID2-395 (integration), ID2-396
(ancestor), ID2-397 (PPO model), ID2-398 (tests and Pendulum experiment), ID2-428 (Pendulum proof).

## Context

Every Hercule model so far is either tabular TD or off-policy with a replay buffer. PPO is the
first on-policy algorithm: it collects a rollout of `n_steps` transitions with the current policy,
computes advantages with GAE, runs several epochs of minibatch updates on a clipped surrogate,
then throws the rollout away.

About half of what `OffPolicyReplayModel` owns is not about replay at all: seeding order, the
owned NumPy generator and the seeded first reset, the observation pipeline (frame stack, affine
rescale, `_as_network_input`), the Box action map, `act`/`predict`/`begin_episode`, the device,
the counters and the core of checkpoint assembly. The user chose **option A**: extract those into a
common abstract base, `EpisodicModelBase`, that both `OffPolicyReplayModel` and a new
`OnPolicyRolloutModel` extend, instead of copying them.

Out of scope: vector environments, observation normalisation, learning-rate annealing, gSDE,
per-update diagnostics in `run_info.json` (they go to Python `logging`), any `reports/` change,
TD3 (separate branch, `specs/009-td3`).

## User Story 1 - Benchmark PPO from a YAML (Priority: P1)

A researcher names `ppo` under `models:` in a config with a continuous-action environment and runs
`hercule learn` as usual. One Hercule epoch is still one episode, so `learn_max_epoch`,
`EpochResult`, the reports and the comparison with DQN/SAC/DDPG keep their meaning.

## User Story 2 - Existing models are untouched by the refactor (Priority: P1)

A researcher resuming a DQN, SAC or DDPG run, or loading an old checkpoint, sees no difference:
same weights from the same seed, same checkpoint format, same loading of every format already on
disk.

## Requirements

### Ancestor refactor (ID2-396)

- **FR-001**: `EpisodicModelBase` (`src/hercule/models/episodic.py`, abstract) holds the pieces
  listed in research.md D2 "common base" rows, moved **verbatim**: seeding (torch, `random`,
  owned `Generator`) immediately before `_build_networks()`; seeded first reset only, never on
  resume; observation pipeline; `_cache_action_bounds`, `to_env_action`, `to_policy_action`;
  `act`, `predict`, `begin_episode`; device; epoch/step counters; the core of `_export`/`_import`
  (`networks_b64`, `optimizer_state_b64`, `rng_state_b64`, counters, `_extra_state()`).
- **FR-002**: `OffPolicyReplayModel` subclasses `EpisodicModelBase` and keeps only what is
  replay-specific: the replay buffer, its `run_epoch`, `_update(batch)`, `_ready_to_update`,
  `_on_training_step`, target synchronisation, the legacy `q_network_state_dict` import branch,
  and its `format_version` 3. Its public and protected surface is unchanged (every method a
  subclass or a test reaches is still reachable on it).
- **FR-003**: The refactor is behaviour-preserving: for DQN, SAC and DDPG, from the same seed,
  every weight, optimizer state, RNG state, episode reward and checkpoint key is bit-identical
  before and after (checked by a golden comparison run on the parent commit and on the refactor,
  recorded in tasks.md), and every existing test passes unchanged.
- **FR-004**: `Encoder` stays in `off_policy` and is imported from there.

### On-policy ancestor (ID2-396)

- **FR-005**: `OnPolicyRolloutModel` (`src/hercule/models/on_policy/__init__.py`, abstract)
  subclasses `EpisodicModelBase`. `run_epoch(train_mode)` runs exactly one episode and returns one
  `EpochResult` whose reward is the **raw** episode reward.
- **FR-006**: The rollout buffer persists across `run_epoch` calls. After each training step, when
  it holds `n_steps` transitions, the model computes GAE, calls `_update(batch)` once (all epochs,
  all minibatches), clears the buffer and continues the episode. An update may therefore happen
  mid-episode.
- **FR-007**: GAE with three bootstrap cases (research.md D3): `delta_t = r_t + gamma *
  bootstrap_t - V(s_t)`, `bootstrap_t = 0` if the step terminated, `V(s_{t+1})` otherwise (on a
  truncation `s_{t+1}` is the final observation; on a rollout cut it is the next state of the
  ongoing episode); `A_t = delta_t + gamma * lambda * (1 - episode_end_t) * A_{t+1}` with
  `episode_end = terminated or truncated`; `return_t = A_t + V(s_t)`.
- **FR-008**: Reward scaling, training only, on by default (`normalize_reward`): divide each reward
  by the running standard deviation of the discounted return (`gymnasium.wrappers.NormalizeReward`
  semantics, the agent's gamma, running return reset at any episode end, no mean subtraction, no
  clip). Its statistics are checkpointed.
- **FR-009**: `train_mode=False` never touches the rollout buffer, the reward-scaler statistics,
  the counters or any random stream (evaluation is deterministic).
- **FR-010**: Checkpoint: on-policy `format_version` 1, with `networks_b64`,
  `optimizer_state_b64`, `rng_state_b64`, `epoch_count`, `step_count`, `update_count`,
  `reward_scaler`, `frame_stack`, `observation_shape`. The partial rollout is **not** saved; a
  resumed run restarts with an empty rollout (D8). Decoding stays `weights_only=True`.
- **FR-011**: Every random draw goes through a checkpointed stream (torch's global RNG or the
  model's own `Generator`), never `np.random.*`.

### PPO model (ID2-397)

- **FR-012**: Model `ppo` (`src/hercule/models/ppo/__init__.py`), `supported_spaces = {(BOX, BOX)}`;
  a `Discrete` action space is rejected by `configure()` and skipped by `Supervisor`.
- **FR-013**: Actor: `Encoder` then a linear mean head (orthogonal init, gain 0.01, zero bias) and a
  state-independent `log_std` `nn.Parameter` initialised at `log_std_init` (default -0.5), inside
  the actor module so it travels in `networks_b64["actor"]`; clamped to `[-20, 2]` when used.
  Critic: its own `Encoder` then a linear value head (orthogonal, gain 1.0, zero bias).
- **FR-014**: Tanh-squashed Gaussian: `z ~ N(mean(s), std)`, executed action
  `to_env_action(tanh(z))`, **stored action `z`** (pre-tanh). Log-density
  `log N(z; mean, std) - sum(2 * (log 2 - z - softplus(-2z)))`, evaluated at the stored `z` during
  the update (no `atanh`). Deterministic action `tanh(mean)`.
- **FR-015**: Update: `n_epochs` passes, each over a fresh permutation of the rollout split into
  minibatches of `batch_size`; per-minibatch advantage normalisation (when `normalize_advantage`);
  clipped surrogate with `clip_range`; value loss `0.5 * mean((V - return)^2)` weighted by
  `vf_coef`; entropy bonus weighted by `ent_coef`; one Adam (`eps = 1e-5`) over actor, `log_std`
  and critic; global gradient-norm clip at `max_grad_norm`. Per-update diagnostics (approximate KL,
  clip fraction, losses, explained variance, `log_std`, saturation fraction) are logged.
- **FR-016**: Hyperparameters and defaults: `learning_rate` 3e-4, `n_steps` 2048, `batch_size` 64,
  `n_epochs` 10, `discount_factor` 0.99, `gae_lambda` 0.95, `clip_range` 0.2, `vf_coef` 0.5,
  `ent_coef` 0.0, `max_grad_norm` 0.5, `normalize_advantage` true, `log_std_init` -0.5,
  `normalize_reward` true, `frame_stack` 0, `seed` 42.
- **FR-017**: `load_from_dict()` is implemented so `hercule play` works.

### Tests and experiment (ID2-398)

- **FR-018**: Unit tests: registry and defaults, Discrete rejection, the three GAE cases and trace
  cut on stub data, reward scaler, `train_mode=False` purity, deterministic evaluation, log-density
  at the stored `z`, clipped-surrogate value against a hand computation, mid-episode update trigger,
  same-seed determinism, checkpoint round-trip (identical predictions after reload, scaler and
  `update_count` restored, empty rollout after resume).
- **FR-019**: `experiments/ppo_pendulum.yaml`: `Pendulum-v1`, `ppo` with default hyperparameters,
  `seed` swept over `[0, 1, 2]`, `learn_max_epoch` 1000, `test_epoch` 20.

## Success Criteria

- **SC-001** (ID2-428): On `Pendulum-v1`, after 1000 training episodes (200k steps) with the
  default hyperparameters, the **median over seeds 0, 1, 2** of the mean test reward over 20
  episodes is greater than -200. Measured through `hercule learn experiments/ppo_pendulum.yaml`
  (which tests a reloaded model) and as a `slow` test. If missed, the honest number and what was
  tried are recorded; the bar is not lowered.
- **SC-002**: Every pre-existing test passes unchanged; the golden comparison of FR-003 is
  identical.
- **SC-003**: Two PPO runs with the same seed produce identical weights and rewards.
- **SC-004**: A PPO checkpoint round-trip restores actor (including `log_std`), critic, optimizer,
  RNG streams, counters, `update_count` and reward-scaler statistics.

## Constitution Impact

`OffPolicyReplayModel` is a Root Class Registry entry. Its public API is unchanged (no abstract
method added, removed or renamed; no signature change), but its ancestry changes and two new
abstract intermediates appear with lifecycle contracts concrete models depend on. Following the
1.3.0 precedent (registry entries for abstract intermediates), the constitution gets a MINOR bump
to 1.4.0 adding `EpisodicModelBase` and `OnPolicyRolloutModel` to the registry, mirrored in
`AGENTS.md`.

## Measured results

**SC-001 (Pendulum bar): met.** Median over seeds 0/1/2 of the mean test reward over 20 episodes, after
1000 learning episodes: **-175.5 > -200**.

Command: `hercule learn experiments/ppo_pendulum.yaml` (every FR-016 default, Python 3.10, CPU,
`OMP_NUM_THREADS=1`), code at commit `ae4b920`, measured 2026-12-10. Numbers are read from each run's
`run_info.json` `testing_metrics` (Hercule's own test phase, deterministic action `tanh(mean)`).

| Seed | Mean test reward (20 ep.) | Learning reward per 100-episode block (stochastic policy) |
|------|---------------------------|-----------------------------------------------------------|
| 0 | -218.0 | -1131, -869, -505, -240, -181, -230, -231, -272, -241, -248 |
| 1 | -155.2 | -1155, -935, -702, -359, -206, -178, -179, -207, -197, -185 |
| 2 | -175.5 | -1179, -874, -499, -232, -201, -213, -205, -184, -192, -194 |
| **median** | **-175.5** | |

Notes:

- The bar is met by the median, not by every seed: seed 0 ends at -218. Its learning curve peaks at
  episodes 400-500 (-181) and then drifts back to about -245, so a constant learning rate with no
  decay leaves some seed-to-seed spread. Not tuned further: the bar is defined on the median.
- The same saved policies, evaluated deterministically on 20 fixed reset seeds (10000-10019, the
  calibration prototype's protocol), score -201.8 / -133.8 / -133.4 (median -133.8). The test-phase
  numbers above depend on which initial states the test episodes draw.
- The implementation was checked against the calibration prototype before the run: on the same
  weights and batch, one full update matches to about 1e-8 (moves of about 3e-2), and rollout
  collection matches (log-prob 5e-7, value 1e-7, scaled rewards 2e-9 relative, GAE exactly).
- The `EpisodicModelBase` extraction was checked bit-identical against the parent commit `23a3daf`
  (weights, Adam state, RNG streams and rewards hashed for DQN, SAC, DDPG and SAC with frame
  stacking, including a save/load/resume leg).
- `uv run pytest -m "not slow"`: 408 passed, 7 deselected (Python 3.10).
- The slow test `test_ppo_clears_the_pendulum_bar` (its own harness, same defaults) passed on
  2026-12-10 in 394.6 s.
