# Tasks: DDPG

**Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

## Model

- [x] T001 Create `src/hercule/models/ddpg/__init__.py`: hyperparameters (FR-009), `DDPGModel`
  subclassing `OffPolicyReplayModel`, `model_name = "ddpg"`, `supported_spaces`.
- [x] T002 Implement actor, critic and targets (reusing `Encoder`, `ContinuousCritic`), update step,
  Polyak, `_select_action`, `_networks`, `_optimizers`, `load_from_dict`.

## Tests (`tests/models/`)

- [x] T003 Structure: registry discovery, hyperparameter defaults, rejection of `Discrete` actions.
- [x] T004 Objectives: critic target (`terminated` zeroes, `truncated` does not), actor loss,
  Polyak applied once per step on both pairs.
- [x] T005 Action mapping: bounds never violated on the real CarRacing space (SC-002), noise clipped.
- [x] T006 Determinism: same seed same result (SC-003); evaluation consumes no RNG.
- [x] T007 Persistence: checkpoint round-trip and resume including targets and optimizers (SC-004).
- [x] T008 `slow`: Pendulum-v1 mean test reward over 20 episodes > -200 (SC-001).

## Experiment

- [x] T009 `experiments/ddpg_car_racing.yaml` (written as a 2 x 2 grid; cut to 2 noise variants
  after the measured ~27 s/epoch put 4 variants at ~4.6 h, over the 3 h budget).
- [x] T010 Run it, then `uv run hercule report outputs/ddpg_car_racing`; recorded in the
  "Measured results" section of spec.md (SC-005). **Result: bar NOT met.** Mean test reward
  -93.34 (noise 0.1) and -92.93 (noise 0.3) over 20 episodes, WORSE than the random baseline of
  -34.37. Checkpoint size 96.4 MB. Diagnosis in spec.md is hypotheses only, untested.

## Docs and gates

- [x] T011 Add the `ddpg/` line to the model list in `CLAUDE.md`.
- [x] T012 `uv run gen-doc` builds without error (module stays importable).
- [x] T013 `uv run ruff check . --fix && uv run ruff format .` clean.
- [x] T014 `uv run pytest` green (and the `slow` marker for T008).
