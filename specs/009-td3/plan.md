# Implementation Plan: TD3

**Branch**: `009-td3` | **Spec**: [spec.md](./spec.md)

## Summary

Add one registered model, `td3`, under `src/hercule/models/td3/`, subclassing `DDPGModel` and
reusing `ContinuousCritic` for the second critic. No new dependency. `src/hercule/models/ddpg/`
and `src/hercule/models/off_policy/` are not modified.

## Design

- **Ancestor choice**: `DDPGModel` (decision D1 of the spec). Every TD3 change is additive.
- **Networks**: DDPG's four (`actor`, `critic`, `actor_target`, `critic_target`), built first by
  `super()._build_networks()`, then `critic_2` and `critic_2_target`. Same seed, same initial
  weights as DDPG for the first four.
- **Target**: `a' = clamp(mu_targ(s') + clamp(sigma * eps, -c, c), -1, 1)`, `eps` from torch's
  seeded RNG; `y = r + gamma * (1 - terminated) * min(Q1_targ(s', a'), Q2_targ(s', a'))`, under
  `no_grad`. Truncation keeps the bootstrap.
- **Update**: `_update` is overridden as a whole. Every gradient step: increment the
  gradient-step counter, regress both critics on `y` (one Adam each). Only when
  `counter % policy_delay == 0` (as in the reference code, so the first actor step is the second
  gradient step): DDPG's actor step (ascend `Q1(s, mu(s))`, critic 1 frozen, opt-in pre-tanh
  penalty), then Polyak on the three delayed pairs.
- **Acting**: inherited from DDPG unchanged.
- **Persistence**: the ancestor's name-keyed format 3; `_extra_state` adds the gradient-step
  counter. An `_import` override refuses a payload whose `model_name` is not `td3` or whose
  networks lack `critic_2` / `critic_2_target`, because `_import_networks()` silently skips a
  missing name and would leave a random second critic.
- **Registry**: `td3/__init__.py` imports the concrete `DDPGModel`; discovery then sees it in the
  `td3` package's namespace too and re-registers `ddpg` to the same class, which is harmless.

## Constitution check

NONE. No change to any Root Class Registry class (`RLModel`, `TDModel`, `BaseConfig`,
`HyperParamsBase`, `HerculeConfig`, `EpochResult`, `Runner`, `Supervisor`), nor to the
`OffPolicyReplayModel` hook surface, nor to `DDPGModel`. TD3 only adds a registered model, so no
constitution review, version bump or "Constitution Impact" PR section is required.

## Testing

`pytest`, markers `unit` / `slow`. The Pendulum bar (SC-001) is a `slow` test in
`tests/models/test_training_bars.py` with the same values as `experiments/td3_pendulum.yaml`,
and is also run once through the CLI as the recorded ID2-421 proof.
