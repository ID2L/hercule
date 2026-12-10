# Tasks: PPO and the on-policy ancestor

**Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

## Step 1: ancestor refactor (ID2-396)

- [ ] T001 Record the golden baseline on the parent commit (`23a3daf`) and the full test count.
- [ ] T002 Create `src/hercule/models/episodic.py` with `EpisodicModelBase` (code moved verbatim).
- [ ] T003 Reduce `OffPolicyReplayModel` to its replay-specific part on top of it.
- [ ] T004 Golden comparison identical; full suite green with the same count.

## Step 2: on-policy ancestor (ID2-396)

- [ ] T005 `src/hercule/models/on_policy/__init__.py`: `RolloutBuffer`, `RolloutBatch`,
  `compute_gae`, `RewardScaler`, `OnPolicyRolloutModel`.

## Step 3: PPO (ID2-397)

- [ ] T006 `src/hercule/models/ppo/__init__.py`: `PPOHyperParams`, `PPOActor`, `PPOCritic`,
  `PPOModel` (`model_name = "ppo"`, `supported_spaces`, `load_from_dict`).

## Tests (ID2-398)

- [ ] T007 GAE: terminated, truncated, rollout cut, trace cut at episode ends (stub arrays).
- [ ] T008 Reward scaler: matches a hand computation; reset at episode end; state round-trip.
- [ ] T009 Structure: registry, defaults, Discrete rejection, `log_std` init, head init.
- [ ] T010 Objectives: log-density at stored `z`; clipped surrogate vs hand computation;
  mid-episode update trigger; evaluation purity (buffer, scaler, counters, RNG unchanged).
- [ ] T011 Determinism: same seed same result; different seeds differ.
- [ ] T012 Persistence: round-trip (identical predictions, `log_std`, optimizer, scaler,
  `update_count`, counters), empty rollout after resume.
- [ ] T013 `slow`: Pendulum bar, median of seeds 0/1/2 (SC-001).

## Experiment (ID2-398, ID2-428)

- [ ] T014 `experiments/ppo_pendulum.yaml`.
- [ ] T015 Run it; record the measured numbers in spec.md "Measured results".

## Docs and gates

- [ ] T016 Constitution 1.4.0 and `AGENTS.md` registry / extension points; `CLAUDE.md` model list.
- [ ] T017 `uv run ruff check . && uv run ruff format --check .` clean.
- [ ] T018 `uv run gen-doc` builds.
- [ ] T019 Full suite green.
