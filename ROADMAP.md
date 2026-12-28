# Roadmap

Planned Hercule evolutions. Environment-side work on the Crash&Learn `RaceEnv` (multi-lap episodes,
multi-circuit training, the train/held-out circuit split) lives in crash-and-learn's `ROADMAP.md` §7
(items E1–E4). The continuous-action work is done; its design record is
`specs/ROADMAP-continuous-actions.md`.

## H1 — Evaluate on a different environment configuration than the one trained on

**Why.** "Learn on n circuits, test on p unseen ones" is impossible today: `Supervisor.execute_test_phase()`
re-creates exactly the environment configuration of the learning phase. Generalisation is the question a
benchmark of driving agents most needs to answer.

**Proposal.** An optional `test_hyperparameters` list on an environment of the YAML, overriding (key by key)
its `hyperparameters` for the test phase only:

```yaml
environments:
  - name: "RaceEnv-v0"
    entry_point: "race_env:RaceEnv"
    python_path: ["../custom_environments/race_env"]
    hyperparameters:
      - key: "map_names"
        value: [["example", "Spa", "Monza"]]
    test_hyperparameters:
      - key: "map_names"
        value: [["Silverstone", "Sakhir"]]
```

**Points to settle in the spec.**
- Directory signature: the test overrides must be part of the run directory, or two configs differing
  only in their test circuits would share (and resume) the same run. Likely an `__tst_…` suffix, like
  `act_dis_…` for action discretization.
- List values: `expand_variants()` treats a list as a grid axis, so a hyperparameter whose value *is* a
  list (a set of circuits) needs a way to be passed as one value (above: a list wrapped in a list), or a
  dedicated field.
- Persistence: `environment.json` describes the training environment and is what `hercule play` and the
  reports rebuild; the test configuration needs its own record (e.g. a `test_environment.json`) and the
  reports must label test metrics with the environment they were measured on.
- Governance: `Supervisor` and `HerculeConfig` are in the Root Class Registry, so this needs the
  constitution review and a "Constitution Impact" section in the PR.

**Done when** a config trains SAC on some circuits and reports test metrics measured on circuits it never
saw, and re-running it resumes the same run.

## H2 — Use crash-and-learn's packaged `RaceEnv` instead of Hercule's copy

**Why.** `custom_environments/race_env/` is a copy of the original reference env (with Hercule-side fixes:
no per-step prints, RL controller by default, the reverse-across-the-start-line reward exploit removed).
crash-and-learn now ships its own cleaned, tested package (`src/crash_and_learn/env.py`: physical-unit
actions, seeded LiDAR noise, `map_name`, signed progress reward). Two diverging copies of one environment
make benchmark numbers incomparable across the two repositories.

**Proposal.** Once crash-and-learn exposes a stable entry point (its E4), point the RaceEnv experiments at it
(`entry_point` + a git dependency in the `custom-environments` uv group, pinned to a revision), then delete
`custom_environments/race_env/`. Results under `outputs/race_env_*` were produced by the copy and are not
comparable with the new environment (different reward scale, action units and termination), so rename the
experiments rather than resume them.

**Done when** `experiments/race_env_*.yaml` run against crash-and-learn's package and the copy is gone.
