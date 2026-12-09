# Implementation Plan: DDPG

**Branch**: `008-ddpg` | **Spec**: [spec.md](./spec.md)

## Summary

Add one registered model, `ddpg`, under `src/hercule/models/ddpg/`, subclassing
`OffPolicyReplayModel` and reusing `Encoder` and `ContinuousCritic`. No new dependency.

## Design

- **Ancestor choice**: `OffPolicyReplayModel` directly. `ContinuousActorCriticModel` owns twin
  critics and no target actor; bending it to DDPG would need a hook it does not have.
- **Networks**: actor (tanh output, normalised `[-1, 1]`), critic (state + action), and a target
  copy of each. Separate trunks (no shared encoder).
- **Target**: `y = r + gamma * (1 - terminated) * Q_targ(s', mu_targ(s'))`. Truncation keeps the
  bootstrap.
- **Update**: critic regression on `y`; actor ascends `Q(s, mu(s))`; Polyak with `tau` on both
  pairs after each gradient step.
- **Acting**: warmup uniform for `learning_starts` steps, then `mu(s) + N(0, std)` clipped to
  `[-1, 1]`; evaluation uses `mu(s)` with no RNG draw. `to_env_action` maps to env bounds only
  at `env.step`.
- **Persistence**: via the ancestor's `_networks` / `_optimizers` hook surface; construction
  order of parameterised modules is part of the checkpoint format (see CLAUDE.md gotcha), so
  networks are built in a fixed order after the ancestor's seeding call.

## Constitution check

NONE expected. No change to `RLModel`, `TDModel`, `BaseConfig`, `HyperParamsBase`, `HerculeConfig`,
`EpochResult`, `Runner` or `Supervisor`, nor to the `OffPolicyReplayModel` hook surface. DDPG only
adds a registered model, so no constitution review, version bump or "Constitution Impact" PR
section is required. If implementation needs an ancestor change, stop and re-run this check.

## Testing

`pytest`, markers `unit` / `integration` / `slow`. The Pendulum bar (SC-001) is a `slow` test.
The CarRacing experiment (SC-005) is a recorded run, not a test: a YAML trains and asserts nothing.

## Experiment

`experiments/ddpg_car_racing.yaml`: fast plan, 2 variants over
`exploration_noise_std` in {0.1, 0.3} (a 2x2 grid with `tau` was planned, then cut: measured
~27 s/epoch made four variants ~4.6 h), 150 epochs, 20 test episodes. Not a convergence claim.
