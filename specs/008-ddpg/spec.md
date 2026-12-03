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

TODO: filled in by the orchestrator after the SC-005 run (per-variant mean test reward, run
duration, measured checkpoint size).
