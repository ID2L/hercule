"""Shared scaffolding for on-policy, rollout-based models.

`OnPolicyRolloutModel` owns what every model learning from freshly collected
experience needs on top of `EpisodicModelBase`: the episode loop, the rollout
buffer, generalised advantage estimation, training-time reward scaling and the
update trigger. A concrete algorithm supplies its networks, its sampling step, its
value function and its update.

Three properties are load-bearing.

**GAE distinguishes three cases at a step's successor.** With
`delta_t = r_t + gamma * bootstrap_t - V(s_t)` and the lambda-trace cut at any
episode end:

* *terminated*: the successor is a genuine terminal state, `bootstrap_t = 0`;
* *truncated* (time limit): the successor still has value, `bootstrap_t = V(s_T)`
  of the final observation, but the trace is cut because the next row belongs to a
  different episode;
* *rollout cut* (the buffer filled mid-episode): `bootstrap_t = V(s_{t+1})` and the
  trace does not flow past the last row, so `A_t = delta_t` there.

Mixing them degrades learning silently: `Pendulum-v1` always truncates and never
terminates.

**Evaluation is pure.** `run_epoch(train_mode=False)` touches no buffer, no reward
scaler, no counter and no random stream.

**The reward the episode reports is the RAW reward.** Scaling feeds the learner
only; `EpochResult.reward` stays comparable across models.

A resumed run restarts with an EMPTY rollout: the partial rollout is discarded at
checkpoint time (spec 010, D8), the same stance as the off-policy replay buffer.
"""

import logging
from abc import ABC, abstractmethod
from typing import ClassVar, Generic, NamedTuple

import gymnasium as gym
import numpy as np
from pydantic import PrivateAttr

from hercule.config import HyperParameter, ParameterValue
from hercule.models import HyperParamsType
from hercule.models.episodic import EpisodicModelBase
from hercule.models.epoch_result import EpochResult


logger = logging.getLogger(__name__)


class RolloutBatch(NamedTuple):
    """One full rollout, as numpy arrays whose first axis is time."""

    observations: np.ndarray
    stored_actions: np.ndarray
    log_probs: np.ndarray
    values: np.ndarray
    advantages: np.ndarray
    returns: np.ndarray


class RolloutBuffer:
    """Experience collected since the last update. Cleared after each update."""

    def __init__(self) -> None:
        self._observations: list[np.ndarray] = []
        self._stored_actions: list[np.ndarray] = []
        self._log_probs: list[float] = []
        self._values: list[float] = []
        self._rewards: list[float] = []
        self._bootstrap_values: list[float] = []
        self._episode_ends: list[float] = []

    def add(
        self,
        observation: np.ndarray,
        stored_action: np.ndarray | int,
        log_prob: float,
        value: float,
        reward: float,
        bootstrap_value: float,
        episode_end: bool,
    ) -> None:
        """Append one step. The observation is copied, never aliased."""
        self._observations.append(np.array(observation, copy=True))
        self._stored_actions.append(np.asarray(stored_action))
        self._log_probs.append(float(log_prob))
        self._values.append(float(value))
        self._rewards.append(float(reward))
        self._bootstrap_values.append(float(bootstrap_value))
        self._episode_ends.append(1.0 if episode_end else 0.0)

    def __len__(self) -> int:
        """Number of steps stored."""
        return len(self._rewards)

    def clear(self) -> None:
        """Drop every stored step."""
        self.__init__()

    def arrays(self) -> dict[str, np.ndarray]:
        """Stack everything into arrays shaped `(n, ...)`.

        Returns:
            A mapping with `observations`, `stored_actions`, `log_probs`, `values`,
            `rewards`, `bootstrap_values` and `episode_ends`.
        """
        return {
            "observations": np.stack(self._observations),
            "stored_actions": np.stack(self._stored_actions),
            "log_probs": np.asarray(self._log_probs, dtype=np.float32),
            "values": np.asarray(self._values, dtype=np.float32),
            "rewards": np.asarray(self._rewards, dtype=np.float32),
            "bootstrap_values": np.asarray(self._bootstrap_values, dtype=np.float32),
            "episode_ends": np.asarray(self._episode_ends, dtype=np.float32),
        }


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    bootstrap_values: np.ndarray,
    episode_ends: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Generalised advantage estimation along axis 0.

    `bootstrap_values[t]` is already 0 on a terminated step, `V(s_{t+1})` otherwise
    (the final observation on a truncated step, the next state on a rollout cut).
    The lambda-trace is cut wherever `episode_ends[t]` is 1; the last row is a
    boundary regardless.

    Args:
        rewards: Rewards (scaled, if scaling is on), shape `(n, ...)`.
        values: `V(s_t)` at collection time.
        bootstrap_values: Value of each step's successor, 0 if terminated.
        episode_ends: 1.0 where the step ended an episode (terminated or truncated).
        gamma: Discount factor.
        gae_lambda: GAE lambda.

    Returns:
        `(advantages, returns)` as float32 arrays, `returns = advantages + values`.
    """
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    bootstrap_values = np.asarray(bootstrap_values, dtype=np.float32)
    episode_ends = np.asarray(episode_ends, dtype=np.float32)

    advantages = np.zeros_like(rewards, dtype=np.float32)
    last = np.zeros(rewards.shape[1:], dtype=np.float32)
    for t in reversed(range(rewards.shape[0])):
        delta = rewards[t] + gamma * bootstrap_values[t] - values[t]
        last = delta + gamma * gae_lambda * (1.0 - episode_ends[t]) * last
        advantages[t] = last
    return advantages, advantages + values


class RewardScaler:
    """Scale rewards by the running standard deviation of the discounted return.

    The running return resets at any episode end. Statistics use Welford's update
    with the count starting at 1e-4, mean 0 and variance 1, so the first scale is
    close to 1.
    """

    def __init__(self, gamma: float) -> None:
        """
        Args:
            gamma: Discount factor used for the running return.
        """
        self.gamma = gamma
        self.running_return = 0.0
        self.mean = 0.0
        self.var = 1.0
        self.count = 1e-4

    @property
    def std(self) -> float:
        """The current divisor, `sqrt(var + 1e-8)`."""
        return float(np.sqrt(self.var + 1e-8))

    def scale(self, reward: float, episode_end: bool) -> float:
        """Update the statistics with one reward and return it scaled."""
        self.running_return = self.running_return * self.gamma + reward
        delta = self.running_return - self.mean
        total = self.count + 1
        self.mean += delta / total
        self.var = (self.var * self.count + delta * delta * self.count / total) / total
        self.count = total
        if episode_end:
            self.running_return = 0.0
        return float(reward / np.sqrt(self.var + 1e-8))

    def state_dict(self) -> dict[str, float]:
        """Statistics as python floats, JSON/torch-serialisable."""
        return {
            "return": float(self.running_return),
            "mean": float(self.mean),
            "var": float(self.var),
            "count": float(self.count),
        }

    def load_state_dict(self, state: dict[str, float]) -> None:
        """Restore what `state_dict()` wrote."""
        self.running_return = float(state["return"])
        self.mean = float(state["mean"])
        self.var = float(state["var"])
        self.count = float(state["count"])


class OnPolicyRolloutModel(EpisodicModelBase[HyperParamsType], ABC, Generic[HyperParamsType]):
    """Abstract base for models that learn from a freshly collected rollout.

    Subclasses implement `_build_networks`, `_build_optimizers`, `_select_action`,
    `_networks`, `_optimizers`, `_policy_step`, `_value` and `_update`. The
    hyperparameters must provide `n_steps`, `discount_factor`, `gae_lambda`,
    `normalize_reward` and `frame_stack`.
    """

    _CHECKPOINT_FORMAT_VERSION: ClassVar[int] = 1

    _rollout: RolloutBuffer = PrivateAttr(default_factory=RolloutBuffer)
    _reward_scaler: RewardScaler | None = PrivateAttr(default=None)
    _update_count: int = PrivateAttr(default=0)

    def configure(self, env: gym.Env, hyperparameters: dict[str, ParameterValue]) -> bool:
        """Prepare the model, then create the rollout buffer and the reward scaler.

        Neither draws from any random stream, so their position is immaterial.
        """
        if not super().configure(env, hyperparameters):
            return False
        self._rollout = RolloutBuffer()
        self._reward_scaler = RewardScaler(self.get_hyperparameters().discount_factor)
        self._update_count = 0
        return True

    def run_epoch(self, train_mode: bool = False) -> EpochResult:
        """Run one episode.

        Training steps feed the rollout buffer and trigger an update whenever it is
        full, possibly mid-episode. Evaluation selects deterministic actions and does
        NOTHING else: no buffer, no reward scaler, no counter, no random draw.

        Returns:
            The episode's RAW reward (never the scaled one), length and ending.
        """
        env = self.check_environment_or_raise()
        typed_params = self.get_hyperparameters()

        observation = self._reset_environment(env)

        episode_reward = 0.0
        episode_length = 0
        done = False
        truncated = False

        self.begin_episode()
        obs = self._prime(self._frames, self._to_frame(observation))

        while not done:
            if train_mode:
                env_action, stored_action, log_prob, value = self._policy_step(obs)
            else:
                env_action, _ = self._select_action(obs, training=False)

            next_observation, reward, terminated, truncated, _ = env.step(env_action)
            done = terminated or truncated
            episode_reward += float(reward)
            episode_length += 1

            self._frames.append(self._to_frame(next_observation))
            next_obs = self._stack(self._frames)

            if train_mode:
                scaled_reward = float(reward)
                if typed_params.normalize_reward and self._reward_scaler is not None:
                    scaled_reward = self._reward_scaler.scale(float(reward), done)
                bootstrap = 0.0 if terminated else self._value(next_obs)
                self._rollout.add(obs, stored_action, log_prob, value, scaled_reward, bootstrap, done)
                self._step_count += 1

                if self._rollout_full():
                    self._run_update(typed_params)

            obs = next_obs

        if train_mode:
            self._epoch_count += 1

        return EpochResult(
            reward=float(episode_reward),
            steps_number=episode_length,
            final_state="truncated" if truncated else "terminated",
        )

    def _run_update(self, typed_params: HyperParamsType) -> None:
        """Turn the full rollout into a batch, update, clear."""
        data = self._rollout.arrays()
        advantages, returns = compute_gae(
            data["rewards"],
            data["values"],
            data["bootstrap_values"],
            data["episode_ends"],
            typed_params.discount_factor,
            typed_params.gae_lambda,
        )
        batch = RolloutBatch(
            observations=data["observations"],
            stored_actions=data["stored_actions"],
            log_probs=data["log_probs"],
            values=data["values"],
            advantages=advantages,
            returns=returns,
        )
        diagnostics = self._update(batch)
        self._rollout.clear()
        self._update_count += 1
        logger.debug(f"update {self._update_count}: {diagnostics}")

    # --------------------------------------------------------------------- hooks

    @abstractmethod
    def _policy_step(self, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Sample for training.

        Returns:
            `(env_action, stored_action, log_prob, value)`.
        """

    @abstractmethod
    def _value(self, observation: np.ndarray) -> float:
        """The value estimate of one (stacked) observation."""

    @abstractmethod
    def _update(self, batch: RolloutBatch) -> dict[str, float]:
        """Learn from one full rollout and return diagnostics as python floats."""

    def _rollout_full(self) -> bool:
        """Whether the rollout is ready to be learned from."""
        return len(self._rollout) >= self.get_hyperparameters().n_steps

    # ---------------------------------------------------------------- checkpoint

    def _extra_state(self) -> dict:
        """Update counter, reward statistics, and what the network shapes depend on."""
        return {
            "update_count": self._update_count,
            "reward_scaler": self._reward_scaler.state_dict() if self._reward_scaler is not None else None,
            "frame_stack": self.get_hyperparameters().frame_stack,
            "observation_shape": list(self._stacked_observation_shape),
        }

    def _load_extra_state(self, model_data: dict) -> None:
        """Restore the reward statistics, rebuilding the networks first if the stack differs."""
        saved_stack = model_data.get("frame_stack")
        if saved_stack is not None and self._observation_space is not None:
            typed_params = self.get_hyperparameters()
            if int(saved_stack) != typed_params.frame_stack:
                logger.info(f"Saved model was trained with frame_stack={saved_stack}, rebuilding networks")
                typed_params.frame_stack = int(saved_stack)
                self.hyperparameters = [HyperParameter(key=k, value=v) for k, v in typed_params.to_dict().items()]
                self._rebuild_from_spaces()

        if model_data.get("reward_scaler") is not None and self._reward_scaler is not None:
            self._reward_scaler.load_state_dict(model_data["reward_scaler"])
        if "update_count" in model_data:
            self._update_count = int(model_data["update_count"])

    def _import(self, model_data: dict) -> None:
        """Restore a checkpoint, then discard any partial rollout.

        The rollout is never checkpointed (spec 010, D8): a resumed run starts with
        an empty one, exactly as a resumed off-policy run starts with an empty
        replay buffer.
        """
        super()._import(model_data)
        self._rollout.clear()


__all__ = ["OnPolicyRolloutModel", "RewardScaler", "RolloutBatch", "RolloutBuffer", "compute_gae"]
