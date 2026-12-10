# Tasks: TD3

**Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

## Model (ID2-389, ID2-390)

- [x] T001 Create `src/hercule/models/td3/__init__.py`: `TD3HyperParams` (FR-002), `TD3Model`
  subclassing `DDPGModel`, `model_name = "td3"`.
- [x] T002 Twin critics: `critic_2`, `critic_2_target`, their optimizer, `_networks`,
  `_optimizers`, `_target_pairs` (FR-003, FR-004).
- [x] T003 Clipped double-Q target with target policy smoothing (FR-005, FR-006).
- [x] T004 Delayed actor and delayed-copy updates driven by a checkpointed gradient-step counter
  (FR-007, FR-008).
- [x] T005 Loading guard against non-TD3 payloads (FR-009).

## Tests (ID2-391, `tests/models/`)

- [x] T006 Structure: registry discovery, defaults, `Discrete` action rejected, same initial
  weights as DDPG for the same seed (SC-004).
- [x] T007 Objectives: target uses the delayed actor and both delayed critics with the `min`;
  smoothing noise clipped to `c` and action to `[-1, 1]`; `terminated` zeroes, `truncated` does
  not; actor and all delayed copies do not move on non-delayed steps; the actor objective
  deposits no gradient on either critic; FR-011 (SC-005).
- [x] T008 Determinism (SC-002) and persistence: round-trip and resume of six networks, three
  optimizers and the counter, next actor step on the same gradient step (SC-003); a DDPG
  `model.json` is refused (SC-006).
- [x] T009 `experiments/td3_pendulum.yaml` and a `slow` Pendulum bar test (SC-001).

## Proof and gates

- [x] T010 Existing DDPG and SAC tests unchanged and green (SC-007); registry test lists `td3`.
- [x] T011 Run `experiments/td3_pendulum.yaml` through the CLI and record the measured mean test
  reward in spec.md "Measured results" (ID2-421). **Result: -161.95, bar met.**
- [x] T012 Add the `td3/` line to the model list in `CLAUDE.md`; `gen-doc` builds; ruff clean;
  full `pytest` green.
