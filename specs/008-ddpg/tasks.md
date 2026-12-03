# Tasks: DDPG

**Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

## Model

- [ ] T001 Create `src/hercule/models/ddpg/__init__.py`: hyperparameters (FR-009), `DDPGModel`
  subclassing `OffPolicyReplayModel`, `model_name = "ddpg"`, `supported_spaces`.
- [ ] T002 Implement actor, critic and targets (reusing `Encoder`, `ContinuousCritic`), update step,
  Polyak, `_select_action`, `_networks`, `_optimizers`, `load_from_dict`.

## Tests (`tests/models/`)

- [ ] T003 Structure: registry discovery, hyperparameter defaults, rejection of `Discrete` actions.
- [ ] T004 Objectives: critic target (`terminated` zeroes, `truncated` does not), actor loss,
  Polyak applied once per step on both pairs.
- [ ] T005 Action mapping: bounds never violated on the real CarRacing space (SC-002), noise clipped.
- [ ] T006 Determinism: same seed same result (SC-003); evaluation consumes no RNG.
- [ ] T007 Persistence: checkpoint round-trip and resume including targets and optimizers (SC-004).
- [ ] T008 `slow`: Pendulum-v1 mean test reward over 20 episodes > -200 (SC-001).

## Experiment

- [ ] T009 `experiments/ddpg_car_racing.yaml` (written; confirm it expands to 4 variants).
- [ ] T010 Run it, then `uv run hercule report outputs/ddpg_car_racing`; record results in the
  "Measured results" section of spec.md (SC-005), including measured checkpoint size.

## Docs and gates

- [ ] T011 Add the `ddpg/` line to the model list in `CLAUDE.md`.
- [ ] T012 `uv run gen-doc` builds without error (module stays importable).
- [ ] T013 `uv run ruff check . --fix && uv run ruff format .` clean.
- [ ] T014 `uv run pytest` green (and the `slow` marker for T008).
