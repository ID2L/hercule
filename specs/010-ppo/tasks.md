# Tasks: PPO and the on-policy ancestor

**Spec**: [spec.md](./spec.md) | **Plan**: [plan.md](./plan.md)

## Step 1: ancestor refactor (ID2-396)

- [x] T001 Record the golden baseline on the parent commit (`23a3daf`) and the full test count.
- [x] T002 Create `src/hercule/models/episodic.py` with `EpisodicModelBase` (code moved verbatim).
- [x] T003 Reduce `OffPolicyReplayModel` to its replay-specific part on top of it.
- [x] T004 Golden comparison identical; full suite green.
  Golden script (session scratchpad, not committed): DQN/CartPole, SAC/Pendulum, DDPG/Pendulum and
  SAC/Pendulum with `frame_stack` 2, seed-fixed, 3 training + 2 test episodes, save, reload, 2 more
  training episodes; hashes of every tensor, Adam moment and RNG state, rewards, checkpoint keys.
  Parent `23a3daf` vs refactor `3452aa3`: byte-identical output. (A first version left the reloaded
  run's fresh environment unseeded, so its post-resume episodes differed run to run on the SAME code;
  that is the environment's RNG, which a resume deliberately does not re-seed, not the model. The
  script now seeds that environment once after `load()`.)

## Step 2: on-policy ancestor (ID2-396)

- [x] T005 `src/hercule/models/on_policy/__init__.py`: `RolloutBuffer`, `RolloutBatch`,
  `compute_gae`, `RewardScaler`, `OnPolicyRolloutModel`.

## Step 3: PPO (ID2-397)

- [x] T006 `src/hercule/models/ppo/__init__.py`: `PPOHyperParams`, `PPOActor`, `PPOCritic`,
  `PPOModel` (`model_name = "ppo"`, `supported_spaces`, `load_from_dict`).

## Tests (ID2-398)

- [x] T007 GAE: terminated, truncated, rollout cut, trace cut at episode ends (stub arrays).
- [x] T008 Reward scaler: matches a hand computation; reset at episode end; state round-trip.
- [x] T009 Structure: registry, defaults, Discrete rejection, `log_std` init, head init.
- [x] T010 Objectives: log-density at stored `z`; clipped surrogate vs hand computation;
  mid-episode update trigger; evaluation purity (buffer, scaler, counters, RNG unchanged).
- [x] T011 Determinism: same seed same result; different seeds differ.
- [x] T012 Persistence: round-trip (identical predictions, `log_std`, optimizer, scaler,
  `update_count`, counters), empty rollout after resume.
- [x] T013 `slow`: Pendulum bar, median of seeds 0/1/2 (SC-001). Passed (`pytest -m slow -k ppo_clears_the_pendulum_bar`, 394.6 s).

## Experiment (ID2-398, ID2-428)

- [x] T014 `experiments/ppo_pendulum.yaml`.
- [x] T015 Run it (median -175.5 > -200); record the measured numbers in spec.md "Measured results".

## Docs and gates

- [x] T016 Constitution 1.4.0 and `AGENTS.md` registry / extension points; `CLAUDE.md` model list.
- [x] T017 `uv run ruff check . && uv run ruff format --check .` clean.
- [x] T018 `uv run gen-doc` builds.
- [x] T019 Full suite green: `pytest -m "not slow"` 408 passed, 7 deselected (Python 3.10).
