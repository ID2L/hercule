# Feature Specification: DDPG (Deep Deterministic Policy Gradient)

**Feature Branch**: `008-ddpg`
**Status**: Draft
**Input**: Phase 3 of `specs/ROADMAP-continuous-actions.md`, narrowed to DDPG
(Lillicrap et al., arXiv:1509.02971) on top of the off-policy scaffolding delivered by
`specs/007-sac-continuous-control/`.

## Context

Hercule now has one continuous-control model (SAC). DDPG is the simplest deterministic-actor
method: one actor, one critic, and a delayed (target) copy of each. It is the natural baseline
below TD3 and SAC, and a cheap second data point on `Box` action spaces.

Out of scope: TD3, DecQN, any `reports/` code, any API change to existing base classes.

## User Story 1 - Benchmark DDPG from a YAML (Priority: P1)

A researcher names `ddpg` under `models:` in a config with a continuous-action environment and a
hyperparameter grid, and runs `hercule learn` as usual. No registration code is needed: the
model is discovered from `src/hercule/models/ddpg/`.

## Requirements

- **FR-001**: Model `ddpg` (`model_name = "ddpg"`) lives in `src/hercule/models/ddpg/` and subclasses
  `OffPolicyReplayModel` **directly**, not `ContinuousActorCriticModel`: that family holds twin
  critics and by design no target actor, while DDPG has ONE critic plus a target actor and a
  target critic.
- **FR-002**: Reuses `Encoder` and `ContinuousCritic`; actor and critic have separate trunks.
- **FR-003**: The policy acts in normalised `[-1, 1]`; rescaling to the environment bounds happens
  only at `env.step`, through `to_env_action`.
- **FR-004**: Training exploration is Gaussian noise (std in normalised space, hyperparameter
  `exploration_noise_std`, default 0.1) clipped to `[-1, 1]`, plus a `learning_starts` uniform
  warmup, both inside `_select_action`.
- **FR-005**: Evaluation is deterministic and consumes no random number.
- **FR-006**: `terminated` (never `truncated`) zeroes the bootstrap term.
- **FR-007**: Polyak averaging runs once per gradient step on both pairs (actor/target actor,
  critic/target critic).
- **FR-008**: Checkpoint covers `_networks` (actor, critic, actor_target, critic_target) and
  `_optimizers` (actor, critic), plus the three RNG streams inherited from the ancestor. Replay
  buffer contents are NOT checkpointed (documented ancestor behaviour: a resumed run refills it).
- **FR-009**: Hyperparameters and defaults: `actor_learning_rate` 1e-4, `critic_learning_rate` 1e-3,
  `discount_factor` 0.99, `tau` 0.005, `batch_size` 256, `replay_buffer_size` 100000,
  `step_modulo` 1, `learning_starts` 1000, `exploration_noise_std` 0.1, `frame_stack` 0, `seed` 42.
- **FR-010**: `supported_spaces` declares a `Box` action space; a `Discrete` one is skipped by
  `Supervisor`, never silently accepted.

## Success Criteria

- **SC-001**: On `Pendulum-v1`, mean test reward over 20 episodes is greater than -200
  (`slow` test).
- **SC-002**: On the real `CarRacing-v3` action space (low `[-1, 0, 0]`, high `[1, 1, 1]`) the
  action sent to the environment never violates the bounds, including under exploration noise.
- **SC-003**: Two runs with the same seed produce identical results.
- **SC-004**: Checkpoint round-trip and resume restore every network, target copy and optimizer.
- **SC-005**: A fast CarRacing experiment (`experiments/ddpg_car_racing.yaml`) is run and its mean
  test reward recorded against the random baseline of -34.37 (20 episodes, seeds 1000-1019,
  measured in `specs/007-sac-continuous-control/spec.md`). No bar is claimed: report honestly.

## Measured results

**SC-005: recorded, and the result is negative. DDPG on CarRacing-v3 ended WORSE than the
random-policy baseline (-34.37) in this fast plan. No bar was lowered and none is claimed.**

Run: `uv run hercule learn experiments/ddpg_car_racing.yaml`, 150 epochs x up to 1000 steps,
20 test episodes per variant, seed 42, `learning_starts` 2000, `step_modulo` 4, `batch_size` 64,
`replay_buffer_size` 20000, `frame_stack` 3, actor/critic learning rate 1e-4 / 1e-3, tau 0.005.

| `exploration_noise_std` | Epochs | Mean test reward (20 eps) | Test min / max | Random baseline |
|---|---|---|---|---|
| 0.1 | 150 | **-93.34** | -93.99 / -92.62 | -34.37 |
| 0.3 | 150 | **-92.93** | -94.30 / -89.32 | -34.37 |

Mean learning-phase reward per block of 25 epochs (epochs 0-24, 25-49, ...):

- noise 0.1: -51.4, -25.4, -84.8, -92.7, -91.5, -92.2
- noise 0.3: -47.4, -78.9, -79.1, -79.3, -79.2, -78.4

The first blocks are dominated by the uniform-random warmup and early policy, which sit near the
random baseline; the curves then degrade and stay flat at about -92 / -79. Every test episode
runs the full 1000 steps (truncated, never terminated).

Cost and size: measured about 22.9 min per 50 epochs (about 27 s per epoch) on this machine, so
the planned 2 x 2 grid (4 variants, noise x tau) would have taken about 4.6 h and was cut to the
two noise levels (about 2.3 h of training); `tau = 0.02` was NOT run. The `exploration_noise_std
= 0.1` variant was interrupted at its epoch-100 checkpoint and resumed from it, so its last 50
epochs restarted with an EMPTY replay buffer (documented behaviour of resumed off-policy runs).
Each `model.json` is 96,444,967 bytes (about 96 MB).

Report: `uv run hercule report outputs/ddpg_car_racing` produced `comparative_report.{py,ipynb,html}`
under `outputs/ddpg_car_racing/CarRacing-v3/<env signature>/` (git-ignored; PDF skipped, no
browser print available).

## Diagnosis (hypotheses only, NOT tested)

The test rewards sit at about -93 with a spread under 2 across 20 episodes. Over 1000 steps the
per-frame penalty alone is -0.1 per step (-100), so the car collects almost no track-tile reward:
this looks like a near-constant action policy (for example a saturated actor stuck at one output
or a car that barely moves), not a noisy but moving policy. Candidate causes, none verified:

1. **Too little learning.** 150 epochs with `learning_starts` 2000 steps and `step_modulo` 4 is
   about 37k gradient steps at batch 64; DDPG on pixels may need far more, and the actor learning
   rate (1e-4) was too slow on Pendulum (see below) so it may be too slow here too.
2. **Tanh saturation / collapse.** Without reward normalisation or an action penalty the critic's
   gradient can push the actor's pre-activations into the saturated region of `tanh`, after which
   the actor gradient vanishes and the policy outputs a fixed action.
3. **Reward scale.** CarRacing rewards are not normalised; large early value errors can destabilise
   the critic, and the degradation after epoch 25-60 is consistent with that.
4. **Exploration.** Gaussian noise of 0.1 or 0.3 in normalised space on a 3-dimensional action
   with a gas/brake floor at 0 may explore poorly compared with the uniform warmup.
5. **Resume artefact (variant 0.1 only).** The last 50 epochs restarted with an empty replay
   buffer; this cannot explain the degradation seen before epoch 100 or in the other variant.

Related, measured elsewhere in this feature: on `Pendulum-v1` the default actor learning rate
1e-4 failed the -200 bar (mean about -262 / -944 depending on thread count) and the bar was met
with `actor_learning_rate` 3e-4 (about -142 at 300 epochs in a tuning run). This points at the
default actor learning rate being too small, but was not tried on CarRacing.

Next steps if this is pursued (out of scope here): a longer run, higher actor learning rate,
reward scaling, and logging the actor's raw output to confirm or reject saturation.
