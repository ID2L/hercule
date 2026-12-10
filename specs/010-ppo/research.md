# Research: PPO and the on-policy ancestor

Condensed from crash-and-learn `docs/notes/ppo-research.md` (ID2-383), whose design and
Pendulum bar the user validated. Same "Decision / Rationale / Alternatives" shape as
`specs/007-sac-continuous-control/research.md`. The full note keeps the sources, the race-specific
values, throughput measurements and the first-hour watch list.

## User decisions on the open questions

| Q | Decision |
|---|---|
| Q1 ancestor | **Option A**: extract `EpisodicModelBase` from `OffPolicyReplayModel`, behaviour-preserving |
| Q2 bar | Mean test reward over 20 episodes > -200 after 1000 episodes, **median of seeds 0/1/2** |
| Q3 partial rollout | Discarded at checkpoint time |
| Q4 learning rate | Constant (no annealing) |
| Q5 diagnostics | Python `logging` only |
| Q6 vector envs | Postponed |
| Q7 observation normalisation | Off |

## D1: one epoch is one episode

**Decision.** `run_epoch` runs one episode; the rollout buffer persists across calls and the
update fires as soon as it holds `n_steps` transitions, possibly mid-episode (as in SB3/CleanRL).
**Rationale.** `learn_max_epoch`, `EpochResult`, reports and every comparison keep their unit.
**Rejected.** One epoch = one rollout (reward of an arbitrary window, incomparable); update only
at episode ends (batch size depends on episode length).

## D2: class layout

```
RLModel
└── EpisodicModelBase              [ABC] seeding, observation pipeline, action map,
    │                                    act/predict/begin_episode, device, counters,
    │                                    checkpoint core
    ├── OffPolicyReplayModel       [ABC] replay buffer, per-step update loop, target sync,
    │   │                                legacy import + key migration, format_version 3
    │   ├── DeepQLearningModel, DDPGModel
    │   └── ContinuousActorCriticModel → SACModel
    └── OnPolicyRolloutModel       [ABC] rollout buffer, GAE, reward scaler,
        │                                rollout-boundary update trigger, format_version 1
        └── PPOModel
```

**Rationale.** Removes duplication of ~300 lines whose ordering subtleties took three adversarial
rounds to settle. The cost is a refactor of a registry class, gated by a bit-identity comparison.
**Rejected.** Option B (copy now, refactor later: two copies drift); PPO as a subclass of
`OffPolicyReplayModel` (inherits a replay buffer and legacy import paths it never uses).

## D3: GAE with three bootstrap cases

`delta_t = r_t + gamma * bootstrap_t - V(s_t)`, `bootstrap_t = 0` on termination, `V(s_{t+1})`
otherwise (truncation: final observation; rollout cut: next state). The lambda-trace is cut at
any episode end. This is SB3's `compute_returns_and_advantage` plus its truncation fix (issue
#633). Pendulum always truncates and never terminates, so mixing the cases degrades it silently.

## D4: policy distribution

Tanh-squashed Gaussian, stored action = pre-tanh `z`, state-independent `log_std` at -0.5, mean
head orthogonal gain 0.01. Only option honouring the roadmap rule "the buffer stores
`stored_action` only, `env_action` is a deterministic function of it". Andrychowicz et al. 2021:
tanh slightly better than clipping, initial std ~0.5 best, small last policy layer.
**Rejected.** Clipped Gaussian (two actions per step), Beta (no reuse), state-dependent `log_std`
(not the PPO convention), gSDE (out of scope).

## D5: deterministic action

`tanh(mean)`, no random draw. Same export contract as SAC's adapter.

## D6: normalisation

Observation normalisation off (the affine rescale from Box bounds only); reward scaling on,
training-only, statistics checkpointed. Deviation from Andrychowicz et al.'s "always normalise
observations" is deliberate: the race observation is already bounded, and normalisation would
couple the exported graph to running statistics.

## D7 / D8

Single environment. Partial rollout discarded at checkpoint (resume restarts an empty rollout;
same stance as the off-policy empty replay buffer).

## Calibration (prototype, not Hercule code)

A 200-line single-file PPO mirroring this design, Pendulum-v1, `n_steps` 2048, minibatch 64,
10 epochs, deterministic evaluation on 20 fixed reset seeds. Mean return per seed 0 / 1 / 2:

| Config | 50k | 100k | 150k | 200k | 250k | 300k |
|---|---|---|---|---|---|---|
| **B: gamma 0.99, lr 3e-4 (defaults)** | -183 / -241 / -309 | -135 / -134 / -138 | -135 / -134 / -135 | -136 / -134 / -133 | -135 / -135 / -209 | -134 / -135 / -134 |
| A: gamma 0.9, lr 1e-3 (zoo) | -166 / -170 / -150 | -150 / -165 / -650 | -149 / -143 / -515 | -166 / -158 / -200 | -151 / -142 / -265 | -143 / -148 / -473 |
| C: gamma 0.9, lr 3e-4 | -164 / -170 / -174 | -166 / -152 / -152 | -153 / -143 / -150 | -146 / -143 / -158 | -146 / -144 / -150 | -167 / -152 / -159 |

The defaults solve Pendulum from 100k steps on all seeds, so 1000 episodes (200k steps) leaves a
2x budget margin. Hercule's test episodes reset from the environment's own RNG, so expect the same
mean within about ±15.
