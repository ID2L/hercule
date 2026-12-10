# Feature Specification: TD3 (Twin Delayed Deep Deterministic policy gradient)

**Feature Branch**: `009-td3`
**Status**: Implemented; SC-001 met
**Input**: Phase 3 of `specs/ROADMAP-continuous-actions.md`, narrowed to TD3 (Fujimoto et al.,
arXiv:1802.09477) on top of the DDPG model delivered by `specs/008-ddpg/`. Tracked as Linear
ID2-373 (sub-issues ID2-389 model class, ID2-390 delay and smoothing, ID2-391 tests and
Pendulum experiment, ID2-421 Pendulum proof). The design below was validated by the user before
implementation (research ticket ID2-382).

## User Story 1 - Benchmark TD3 from a YAML (Priority: P1)

A researcher names `td3` under `models:` in a config with a continuous-action environment and a
hyperparameter grid, and runs `hercule learn` as usual. No registration code is needed: the
model is discovered from `src/hercule/models/td3/`.

## Class defaults versus experiment values

The class defaults are the ones of FR-002 and of the "Hyperparameter defaults and sources"
table below: actor and critic learning rate 3e-4, `learning_starts` 1000, `replay_buffer_size`
100000 (DDPG's), `actor_preactivation_penalty` 0.0, `policy_delay` 2, `target_policy_noise`
0.2, `target_noise_clip` 0.5. Values tuned for a specific environment (for example the race
night: `learning_starts` 25000, `replay_buffer_size` 300000, penalty 0.001) belong in that
experiment's YAML, never in the class defaults.


## Context

Hercule `main` has two continuous-control models on `OffPolicyReplayModel`:

- `sac` on `ContinuousActorCriticModel` (twin critics `critic_1`/`critic_2`, their delayed
  copies, and by design no delayed actor);
- `ddpg` directly on `OffPolicyReplayModel` (one critic, a deterministic `tanh` actor, a delayed
  copy of each, Gaussian exploration in normalised coordinates, opt-in
  `actor_preactivation_penalty`).

TD3 (Fujimoto, van Hoof, Meger, "Addressing Function Approximation Error in Actor-Critic
Methods", ICML 2018, arXiv:1802.09477) is DDPG with three changes:

1. **Clipped double Q-learning**: two critics; the learning target uses the smaller of the two
   delayed critics.
2. **Delayed policy updates**: the actor and all delayed copies move once every `d` critic
   updates (`d = 2`).
3. **Target policy smoothing**: the delayed actor's action in the target gets clipped Gaussian
   noise, `a' = clip(mu_target(s') + clip(N(0, sigma), -c, c), -1, 1)`, `sigma = 0.2`, `c = 0.5`.

Out of scope: any change to `ddpg`, `sac`, `OffPolicyReplayModel` or `ContinuousActorCriticModel`;
replay-buffer data structures; network sizes.

## Decision D1: `TD3Model` subclasses `DDPGModel`; DDPG is not modified

The roadmap phrase "DDPG is TD3 with `policy_delay=1`, no target noise, one critic" is true of the
algorithm, and Stable-Baselines3 implements it literally (its `DDPG` is a `TD3` with fixed flags).
It is **not** adopted as a class layout here, for three reasons specific to this codebase:

- **Construction order is observable behaviour.** `OffPolicyReplayModel` seeds torch once before
  `_build_networks()`, and every `nn.Linear` draws from that RNG. Moving DDPG under a TD3 base
  that builds a variable number of critics would change DDPG's seeded initial weights and break
  its pinned determinism and objective tests.
- **A renamed network silently loads as random weights.** `_import_networks()` skips any name of
  `_networks()` that the payload lacks, without error. If DDPG's `critic` became `critic_1` (or
  if a shared base renamed anything), every existing DDPG `model.json` would load with a freshly
  initialised critic and no warning. Keeping DDPG untouched removes that risk entirely.
- **The subclass is additive.** Every TD3 change is "DDPG plus something": one more critic pair,
  a noise term and a `min` in the target, a counter around the actor step. Nothing of DDPG has to
  be removed or made conditional.

Rejected alternatives:

- *One class with flags (`n_critics`, `policy_delay`, `target_noise`), DDPG = TD3 with flags.*
  Rejected for the two checkpoint/determinism reasons above. It would also need a key migration
  table for existing DDPG checkpoints.
- *TD3 on `ContinuousActorCriticModel` (reusing SAC's twin critics) plus a delayed actor.* That
  family's documented decision is "no delayed actor"; TD3 would have to re-add exactly what DDPG
  already has (delayed actor, deterministic actor, exploration noise, pre-tanh penalty) and
  duplicate it. Its network names (`critic_1`, `critic_1_target`) are also not DDPG's.

Consequence: one critic stays the DDPG model and is not a TD3 flag. TD3 keeps two ablation
flags (`policy_delay = 1`, `target_policy_noise = 0`) so the delay and smoothing can be switched
off one at a time; the twin critics are always on.

## Requirements

- **FR-001**: Model `td3` (`model_name = "td3"`) lives in `src/hercule/models/td3/` and subclasses
  `DDPGModel`. `src/hercule/models/ddpg/` is not modified (no diff), and all DDPG tests pass
  unchanged.
- **FR-002**: `TD3HyperParams` subclasses `DDPGHyperParams` and adds:
  `policy_delay` (int, `ge=1`, default 2), `target_policy_noise` (float, `ge=0`, default 0.2,
  normalised coordinates), `target_noise_clip` (float, `ge=0`, default 0.5, normalised
  coordinates). It overrides two defaults: `actor_learning_rate` 3e-4 and `critic_learning_rate`
  3e-4 (the TD3 authors' reference code; DDPG's 1e-4 actor rate already failed the Pendulum bar
  in 008). All other defaults are DDPG's, including `actor_preactivation_penalty = 0.0`
  (paper-faithful) and `learning_starts = 1000` (Hercule convention; experiments override it).
- **FR-003**: `_build_networks()` calls `super()._build_networks()` first, then builds
  `critic_2` and `critic_2_target` (a `ContinuousCritic` each), copies `critic_2` into
  `critic_2_target` and freezes the copy. The first four networks are therefore constructed in
  the same order as DDPG's, so for the same seed TD3's actor, critic and their delayed copies
  have the same initial weights as DDPG's (pinned by a test).
- **FR-004**: `_networks()` returns DDPG's four names plus `critic_2` and `critic_2_target`.
  `_optimizers()` returns DDPG's `actor` and `critic` plus `critic_2` (a separate Adam with
  `critic_learning_rate`; Adam is per-parameter, so this is numerically the same as the reference
  code's single Adam over both critics with summed losses). `_target_pairs()` adds
  `(critic_2, critic_2_target)`.
- **FR-005**: Learning target:
  `y = r + gamma * (1 - terminated) * min(Q1_target(s', a'), Q2_target(s', a'))` with
  `a' = clamp(mu_target(s') + clamp(sigma * eps, -c, c), -1, 1)`, `eps ~ N(0, I)` drawn from
  torch's RNG, all under `no_grad`. `terminated` only, never `truncated` (as in DDPG FR-006).
- **FR-006**: Both critics regress to the same `y` at the stored action, every gradient step.
- **FR-007**: Every `policy_delay`-th gradient step, and only then: the actor step (ascend
  `Q1(s, mu(s))` only, critic 1 frozen, `actor_preactivation_penalty` applied exactly as in DDPG),
  then Polyak averaging of all three delayed copies (actor, critic 1, critic 2) with `tau`. This
  matches the reference code, where the delayed copies move inside the delayed branch.
- **FR-008**: The gradient-step counter that drives the delay is written by `_extra_state()`
  (extending DDPG's through `super()`) and restored by `_load_extra_state()`, so a resume keeps
  the delay phase. No checkpoint format version bump: the payload shape (`format_version` 3,
  name-keyed networks and optimizers) is unchanged; only the set of names is larger.
- **FR-009**: Loading guard: `TD3Model` refuses (raises a clear `ValueError`) a payload whose
  `model_name` is present and not `"td3"`, or whose `networks_b64` lacks `critic_2` or
  `critic_2_target`. Without it, loading a DDPG `model.json` into TD3 would succeed with a random
  second critic (see D1).
- **FR-010**: Exploration, warmup, action mapping, evaluation determinism and `supported_spaces`
  are inherited from DDPG unchanged (Gaussian `exploration_noise_std` in normalised coordinates,
  clipped to `[-1, 1]`; uniform warmup for `learning_starts` steps; no random draw at evaluation).
- **FR-011**: With `policy_delay = 1` and `target_policy_noise = 0`, the critic-1/actor update is
  DDPG's update with the target `min`-ed against a second critic: pinned by a test that compares
  the learning target with an independently computed value.

## Checkpoint: what changes

| Item | DDPG `model.json` | TD3 `model.json` |
|---|---|---|
| `model_name` | `ddpg` | `td3` |
| `format_version` | 3 | 3 (unchanged) |
| `networks_b64` keys | `actor`, `critic`, `actor_target`, `critic_target` | same four, plus `critic_2`, `critic_2_target` |
| `optimizer_state_b64` keys | `actor`, `critic` | `actor`, `critic`, `critic_2` |
| extra state | `frame_stack`, `observation_shape` | same, plus the gradient-step counter |
| RNG streams, counters | inherited | inherited |

Existing DDPG checkpoints are unaffected (DDPG code unchanged). A DDPG checkpoint is never a TD3
checkpoint (FR-009). TD3's `actor` state dict has DDPG's key layout, so tools that read the actor
of a DDPG checkpoint (e.g. an ONNX export of the deterministic actor) read TD3's the same way.

## Success criteria

- **SC-001**: On `Pendulum-v1`, mean test reward over 20 episodes greater than -200 (`slow` test),
  with `experiments/td3_pendulum.yaml`: `learning_starts` 1000, `batch_size` 256,
  `actor_learning_rate` and `critic_learning_rate` 3e-4, `seed` 42, every other key at its
  default (penalty 0), `learn_max_epoch` 300 (60 000 steps), `test_epoch` 20.
- **SC-002**: Same seed, same results (two runs bit-identical).
- **SC-003**: Checkpoint round-trip and resume restore all six networks, three optimizers and the
  gradient-step counter; a resumed run takes its next actor step on the same gradient step as an
  uninterrupted one.
- **SC-004**: With the same seed, TD3's `actor`, `critic`, `actor_target`, `critic_target` initial
  weights equal DDPG's (FR-003).
- **SC-005**: Objective tests: the target uses the delayed actor and both delayed critics with the
  `min`; the smoothing noise is clipped to `c` and the action to `[-1, 1]`; the actor and the
  delayed copies do not move on non-delayed steps; the actor objective deposits no gradient on
  either critic.
- **SC-006**: Loading a DDPG `model.json` into `TD3Model` raises (FR-009).
- **SC-007**: All existing DDPG and SAC tests pass unchanged.

## Hyperparameter defaults and sources

| Hyperparameter | TD3 default | Fujimoto reference code | SB3 `TD3` | CleanRL `td3_continuous_action` |
|---|---|---|---|---|
| `actor_learning_rate` | 3e-4 | 3e-4 | 1e-3 | 3e-4 |
| `critic_learning_rate` | 3e-4 | 3e-4 | 1e-3 | 3e-4 |
| `discount_factor` | 0.99 | 0.99 | 0.99 | 0.99 |
| `tau` | 0.005 | 0.005 | 0.005 | 0.005 |
| `batch_size` | 256 | 256 | 256 | 256 |
| `learning_starts` | 1000 | 25 000 | 100 | 25 000 |
| `exploration_noise_std` | 0.1 | 0.1 (times `max_action`) | none by default; zoo uses `normal` 0.1 | 0.1 |
| `policy_delay` | 2 | 2 | 2 | 2 |
| `target_policy_noise` | 0.2 | 0.2 | 0.2 | 0.2 |
| `target_noise_clip` | 0.5 | 0.5 | 0.5 | 0.5 |

Hercule acts in normalised `[-1, 1]` coordinates, so the noise values apply directly (the
reference code multiplies by `max_action` to reach the same thing). The 2018 paper itself used
learning rate 1e-3 and batch 100; the authors' later reference code (above) uses 3e-4 and 256.

Sources: Fujimoto et al. 2018, arXiv:1802.09477; reference code `github.com/sfujim/TD3`
(`main.py`, `TD3.py`); Stable-Baselines3 TD3 and DDPG docs ("DDPG can be seen as a special case
of its successor TD3"; `train()` noise and delayed branch); RL Baselines3 Zoo `hyperparams/td3.yml`;
CleanRL `cleanrl/td3_continuous_action.py`.

---


## Measured results

**SC-001 (ID2-421): met.** Mean test reward over 20 episodes **-161.95**, against the bar of
-200.

Run: `uv run hercule learn experiments/td3_pendulum.yaml -o <fresh scratch dir>` (fresh output
directory, so no resume), Python 3.10.11, torch default of 16 threads, 300 training epochs
(60 000 environment steps), 20 test episodes, seed 42, every other key at its class default
(`policy_delay` 2, `target_policy_noise` 0.2, `target_noise_clip` 0.5,
`exploration_noise_std` 0.1, `actor_preactivation_penalty` 0.0).

| Metric | Value |
|---|---|
| Mean test reward (20 episodes) | **-161.95** |
| Test min / max | -351.91 / -2.68 |
| Mean learning reward, last 50 training episodes | -170.13 |
| Wall time (train and test) | 490 s, on a machine shared with other training runs |

For comparison, DDPG in 008 reached about -142 at 300 epochs with actor learning rate 3e-4
(batch 128), and failed the bar with its default 1e-4. This is one seed: the spread of the
test episodes (-352 to -3) is the usual Pendulum spread between start states that need a
swing-up and states that start near the top.
