# Roadmap

Hercule evolutions. Environment-side work on the Crash&Learn `RaceEnv` (multi-lap episodes,
multi-circuit training, the train/held-out circuit split) lives in crash-and-learn's `ROADMAP.md` §7
(items E1–E4). The continuous-action work is done; its design record is
`specs/ROADMAP-continuous-actions.md`.

## H1 — Evaluate on a different environment configuration than the one trained on — done

`test_hyperparameters` on an environment of the YAML overrides its `hyperparameters`, key by key, for the test phase
only. Settled points:
- Directory signature: the overrides join the env signature as `__tst_<signature>`; a config without them keeps its
  previous signature, so existing runs still resume.
- List values: the overrides are one configuration, never a grid, so lists are refused there. A set of circuits is
  passed as one value on the environment side (crash-and-learn's `map_split: "heldout"`, or a comma-separated
  `map_names` string).
- Persistence: the tested environment is saved as `test_environment.json`; `environment.json` still describes the
  training one (what `hercule play` rebuilds), and reports name the test settings in their environment summary.
- Governance: constitution reviewed, no amendment. No public method of a Root Class Registry entry changes signature;
  `EnvironmentConfig` (not a registry entry) gains an optional field and `get_test_config()`;
  `Supervisor.execute_test_phase()` keeps its contract when the field is absent and only swaps the environment it
  tests on when present.

Example: `experiments/crash_and_learn_sac_generalization.yaml` (SAC trained on 19 circuits, tested on 5 unseen).
Tests: `tests/supervisor/test_test_hyperparameters.py`.

## H2 — Use crash-and-learn's packaged `RaceEnv` instead of Hercule's copy — partly done

**Done.** crash-and-learn exposes a documented entry point (its E4, `docs/notes/hercule-entry-point.md`):
`crash_and_learn.registration:make_continuous_env`, with `map_name`/`map_names`/`map_split`, `laps_to_finish`, and
`render_mode` accepted for `hercule play`. `experiments/crash_and_learn_sac_generalization.yaml` runs it through
`entry_point` + `python_path` from a sibling checkout (`../crash-and-learn/src`), checked end to end (learn, test on
held-out circuits, `test_environment.json`).

**Not done, needs a decision: deleting `custom_environments/race_env/`.** Hercule is public and crash-and-learn is
private. A git dependency in the `custom-environments` group would make `uv sync` fail for anyone without access to
crash-and-learn, including this repository's own docs workflow (`uv sync --frozen` with `default-groups = "all"`).
Options: keep the copy as the public example (current state), make crash-and-learn's environment public (e.g. publish
the package), or accept the sibling-checkout requirement and delete the copy. Results under `outputs/race_env_*` come
from the copy and are not comparable with the packaged environment (different reward scale, action units and step
budget).
