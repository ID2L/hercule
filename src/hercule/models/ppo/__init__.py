"""Proximal Policy Optimization (arXiv:1707.06347) for continuous actions.

Design (spec 010, `specs/010-ppo/research.md`):

* D3 -- GAE distinguishes terminated, truncated and rollout-cut steps; see
  `hercule.models.on_policy`.
* D4 -- a tanh-squashed Gaussian with a state-independent `log_std`. The STORED
  action is the pre-tanh sample `z`; the environment action is a deterministic
  function of it, so the rollout never holds two actions per step.
* D5 -- the evaluation action is `tanh(mean)`, with no random draw.
* D6 -- observations are only affinely rescaled from the Box bounds (no running
  statistics); rewards are scaled by the running std of the discounted return, in
  training only, with statistics checkpointed.

The update mirrors the calibration prototype the Pendulum bar was measured with:
per-minibatch advantage normalisation, one Adam (eps 1e-5) over actor and critic
jointly, gradient clipping over both, orthogonal head initialisation.
"""

import logging
from collections.abc import Mapping
from typing import ClassVar, cast

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pydantic import Field, PrivateAttr

from hercule.config import HyperParamsBase, ParameterValue
from hercule.environnements.spaces_checker import SpaceKind, check_space_is_box
from hercule.models.off_policy import Encoder
from hercule.models.on_policy import OnPolicyRolloutModel, RolloutBatch


logger = logging.getLogger(__name__)

# Numerical guard on the policy's log-standard-deviation, not a design choice.
LOG_STD_MIN = -20.0
LOG_STD_MAX = 2.0

_LOG_2 = float(np.log(2.0))
_HALF_LOG_2PI = 0.5 * float(np.log(2.0 * np.pi))


class PPOHyperParams(HyperParamsBase):
    """Type-safe hyperparameters for PPO."""

    learning_rate: float = Field(default=3e-4, gt=0.0, description="Learning rate for actor and critic (one Adam)")
    n_steps: int = Field(default=2048, ge=1, description="Environment steps collected between two updates")
    batch_size: int = Field(default=64, ge=1, description="Minibatch size within an update")
    n_epochs: int = Field(default=10, ge=1, description="Passes over each rollout")
    discount_factor: float = Field(default=0.99, ge=0.0, le=1.0, description="Discount factor (gamma)")
    gae_lambda: float = Field(default=0.95, ge=0.0, le=1.0, description="GAE lambda")
    clip_range: float = Field(default=0.2, gt=0.0, description="Surrogate clipping range")
    vf_coef: float = Field(default=0.5, ge=0.0, description="Value loss coefficient")
    ent_coef: float = Field(default=0.0, ge=0.0, description="Entropy bonus coefficient")
    max_grad_norm: float = Field(default=0.5, gt=0.0, description="Gradient clipping norm")
    normalize_advantage: bool = Field(default=True, description="Normalise advantages per minibatch")
    log_std_init: float = Field(default=-0.5, description="Initial log standard deviation of the policy")
    normalize_reward: bool = Field(default=True, description="Scale training rewards by the running return std")
    frame_stack: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of PREVIOUS observations concatenated to the current one "
            "(0 = current frame only; 3 = current plus the 3 preceding, i.e. 4 frames)."
        ),
    )
    seed: int = Field(default=42, description="Random seed")


def clipped_surrogate_loss(
    new_log_prob: torch.Tensor, old_log_prob: torch.Tensor, advantages: torch.Tensor, clip_range: float
) -> torch.Tensor:
    """The PPO clipped surrogate, as a loss to minimise.

    `-mean(min(ratio * A, clip(ratio, 1 - c, 1 + c) * A))`.
    """
    ratio = (new_log_prob - old_log_prob).exp()
    return -torch.min(ratio * advantages, ratio.clamp(1.0 - clip_range, 1.0 + clip_range) * advantages).mean()


class PPOActor(nn.Module):
    """Gaussian policy in pre-tanh space: encoder, mean head, state-independent log-std."""

    def __init__(self, observation_shape: tuple[int, ...], action_dimensions: int, log_std_init: float) -> None:
        """
        Args:
            observation_shape: Stacked observation shape.
            action_dimensions: Size of the continuous action vector.
            log_std_init: Initial value of every log-std entry.
        """
        super().__init__()
        self.encoder = Encoder(observation_shape)
        self.mean_head = nn.Linear(self.encoder.output_size, action_dimensions)
        self.log_std = nn.Parameter(torch.full((action_dimensions,), float(log_std_init)))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Return the pre-tanh mean, shaped `(batch, d)`."""
        return self.mean_head(self.encoder(observation))

    def clamped_log_std(self) -> torch.Tensor:
        """The log-std within its numerical guard."""
        return self.log_std.clamp(LOG_STD_MIN, LOG_STD_MAX)

    def log_prob(self, observation: torch.Tensor, pre_tanh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-density of the squashed action whose pre-tanh value is `pre_tanh`.

        Gaussian log-density of `z` minus the squashing correction in its stable
        form `2 * (log 2 - z - softplus(-2z))` (the textbook `log(1 - tanh(z)^2)`
        underflows for large `|z|`).

        Returns:
            `(log_prob, mean)` with `log_prob` shaped `(batch,)`.
        """
        mean = self(observation)
        log_std = self.clamped_log_std()
        gaussian = (-0.5 * ((pre_tanh - mean) / log_std.exp()) ** 2 - log_std - _HALF_LOG_2PI).sum(-1)
        correction = (2.0 * (_LOG_2 - pre_tanh - nn.functional.softplus(-2.0 * pre_tanh))).sum(-1)
        return gaussian - correction, mean

    def deterministic(self, observation: torch.Tensor) -> torch.Tensor:
        """The policy's mode `tanh(mean)`. No draw, so no random stream moves."""
        return torch.tanh(self(observation))


class PPOCritic(nn.Module):
    """State-value estimator: encoder then one linear head."""

    def __init__(self, observation_shape: tuple[int, ...]) -> None:
        """
        Args:
            observation_shape: Stacked observation shape.
        """
        super().__init__()
        self.encoder = Encoder(observation_shape)
        self.value_head = nn.Linear(self.encoder.output_size, 1)

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Return one value per batch element, shaped `(batch,)`."""
        return self.value_head(self.encoder(observation)).squeeze(-1)


class PPOModel(OnPolicyRolloutModel[PPOHyperParams]):
    """PPO with a clipped surrogate, GAE and a tanh-squashed Gaussian policy."""

    model_name: ClassVar[str] = "ppo"
    hyperparams_class: ClassVar[type[HyperParamsBase]] = PPOHyperParams
    supported_spaces: ClassVar[frozenset[tuple[SpaceKind, SpaceKind]]] = frozenset({(SpaceKind.BOX, SpaceKind.BOX)})

    _actor: PPOActor | None = PrivateAttr(default=None)
    _critic: PPOCritic | None = PrivateAttr(default=None)
    _optimizer: optim.Optimizer | None = PrivateAttr(default=None)

    @property
    def _action_dimensions(self) -> int:
        """Size of the continuous action vector."""
        return int(np.prod(self._action_space.shape))

    def configure(self, env: gym.Env, hyperparameters: dict[str, ParameterValue]) -> bool:
        """Configure PPO for one continuous-action environment.

        Returns:
            True on success; False when the action space is not a `Box`.
        """
        if not check_space_is_box(env.action_space):
            logger.error(f"PPO requires a Box action space, got {type(env.action_space)}")
            return False
        if not super().configure(env, hyperparameters):
            return False
        logger.info(
            f"'{self.model_name}' configured for a {self._action_dimensions}-dimensional Box action space, "
            f"observation shape {self._stacked_observation_shape}"
        )
        return True

    # --------------------------------------------------------------------- hooks

    def _build_networks(self) -> None:
        """Actor, then critic, then the head initialisation.

        The order is part of the seeded construction sequence: the orthogonal
        initialisations draw from torch's RNG too.
        """
        typed_params = self.get_hyperparameters()
        self._actor = PPOActor(self._stacked_observation_shape, self._action_dimensions, typed_params.log_std_init)
        self._critic = PPOCritic(self._stacked_observation_shape)
        nn.init.orthogonal_(self._actor.mean_head.weight, 0.01)
        nn.init.zeros_(self._actor.mean_head.bias)
        nn.init.orthogonal_(self._critic.value_head.weight, 1.0)
        nn.init.zeros_(self._critic.value_head.bias)

    def _build_optimizers(self) -> None:
        """One Adam over actor (log-std included) and critic."""
        self._optimizer = optim.Adam(
            [*self._actor.parameters(), *self._critic.parameters()],
            lr=self.get_hyperparameters().learning_rate,
            eps=1e-5,
        )

    def _networks(self) -> Mapping[str, nn.Module]:
        """Every module whose weights must survive a resume."""
        if self._actor is None or self._critic is None:
            return {}
        return {"actor": self._actor, "critic": self._critic}

    def _optimizers(self) -> Mapping[str, optim.Optimizer]:
        """Every optimizer whose state must survive a resume."""
        if self._optimizer is None:
            return {}
        return {"ppo": self._optimizer}

    def _network_input(self, observation: np.ndarray) -> torch.Tensor:
        """One observation as a batch of one network input."""
        return self._as_network_input(self._to_frame(observation)).unsqueeze(0)

    def _sample(self, observation: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Draw `z`, return `(x, z, log_prob)`. Draws from torch's stream."""
        x = self._network_input(observation)
        with torch.no_grad():
            mean = self._actor(x)
            std = self._actor.clamped_log_std().exp()
            z = mean + std * torch.randn_like(mean)
            log_prob, _ = self._actor.log_prob(x, z)
        return x, z, log_prob

    def _policy_step(self, observation: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float]:
        """Sample an action; return it with its pre-tanh value, log-density and the state's value."""
        x, z, log_prob = self._sample(observation)
        with torch.no_grad():
            value = self._critic(x)
        stored = z.squeeze(0).cpu().numpy().astype(np.float32)
        env_action = self.to_env_action(np.tanh(stored).astype(np.float32))
        return env_action, stored, float(log_prob.item()), float(value.item())

    def _value(self, observation: np.ndarray) -> float:
        """The critic's value of one observation."""
        with torch.no_grad():
            return float(self._critic(self._network_input(observation)).item())

    def _select_action(self, observation: np.ndarray, training: bool) -> tuple[np.ndarray, np.ndarray]:
        """Choose an action: sampled when training, `tanh(mean)` otherwise (no draw)."""
        if self._actor is None:
            msg = "Model not configured. Call configure() first."
            raise ValueError(msg)
        if training:
            _, z, _ = self._sample(observation)
            stored = z.squeeze(0).cpu().numpy().astype(np.float32)
            return self.to_env_action(np.tanh(stored).astype(np.float32)), stored
        with torch.no_grad():
            squashed = self._actor.deterministic(self._network_input(observation))
        normalised = squashed.squeeze(0).cpu().numpy().astype(np.float32)
        return self.to_env_action(normalised), normalised

    def _update(self, batch: RolloutBatch) -> dict[str, float]:
        """Run `n_epochs` of minibatch updates on one rollout.

        The entropy term is the Gaussian entropy in PRE-tanh space, which is
        state-independent; the squashed entropy has no closed form, and with the
        default `ent_coef` of 0 the term is inert.
        """
        typed_params = self.get_hyperparameters()
        observations = self._as_network_input(batch.observations)
        actions = torch.as_tensor(batch.stored_actions, dtype=torch.float32, device=self._device)
        old_log_probs = torch.as_tensor(batch.log_probs, dtype=torch.float32, device=self._device)
        advantages = torch.as_tensor(batch.advantages, dtype=torch.float32, device=self._device)
        returns = torch.as_tensor(batch.returns, dtype=torch.float32, device=self._device)
        count = observations.shape[0]
        parameters = [*self._actor.parameters(), *self._critic.parameters()]

        kls: list[float] = []
        clip_fractions: list[float] = []
        policy_losses: list[float] = []
        value_losses: list[float] = []

        for _ in range(typed_params.n_epochs):
            permutation = torch.randperm(count)
            for start in range(0, count, typed_params.batch_size):
                index = permutation[start : start + typed_params.batch_size]
                new_log_prob, _ = self._actor.log_prob(observations[index], actions[index])
                advantage = advantages[index]
                # A one-element minibatch (n_steps not a multiple of batch_size) has an
                # undefined standard deviation: torch returns NaN, which would propagate
                # into every weight through the optimizer step with no error raised.
                if typed_params.normalize_advantage and advantage.numel() > 1:
                    advantage = (advantage - advantage.mean()) / (advantage.std() + 1e-8)

                policy_loss = clipped_surrogate_loss(
                    new_log_prob, old_log_probs[index], advantage, typed_params.clip_range
                )
                value_loss = 0.5 * (self._critic(observations[index]) - returns[index]).pow(2).mean()
                entropy = (0.5 + _HALF_LOG_2PI + self._actor.clamped_log_std()).sum()
                loss = policy_loss + typed_params.vf_coef * value_loss - typed_params.ent_coef * entropy

                self._optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(parameters, typed_params.max_grad_norm)
                self._optimizer.step()

                with torch.no_grad():
                    log_ratio = new_log_prob - old_log_probs[index]
                    ratio = log_ratio.exp()
                    kls.append(float(((ratio - 1.0) - log_ratio).mean()))
                    clip_fractions.append(float(((ratio - 1.0).abs() > typed_params.clip_range).float().mean()))
                policy_losses.append(float(policy_loss.detach()))
                value_losses.append(float(value_loss.detach()))

        old_values = batch.values.astype(np.float64)
        returns_np = batch.returns.astype(np.float64)
        return_variance = float(np.var(returns_np))
        explained_variance = (
            float("nan") if return_variance < 1e-12 else 1.0 - float(np.var(returns_np - old_values)) / return_variance
        )
        with torch.no_grad():
            saturation = float((self._actor(observations).abs() > 2.0).float().mean())

        return {
            "approx_kl": float(np.mean(kls)),
            "clip_fraction": float(np.mean(clip_fractions)),
            "policy_loss": float(np.mean(policy_losses)),
            "value_loss": float(np.mean(value_losses)),
            "explained_variance": explained_variance,
            "log_std": float(self._actor.clamped_log_std().mean().item()),
            "saturation_fraction": saturation,
            "reward_scale": self._reward_scaler.std if self._reward_scaler is not None else 1.0,
        }

    def load_from_dict(self, model_data: dict) -> None:
        """Load a trained PPO model from a dictionary, for `hercule play`."""
        self._import(model_data)
        logger.info(f"Loaded {self.model_name} model from dictionary")

    def act(self, observation: np.ndarray, training: bool = False) -> np.ndarray:
        """Choose an action in the environment's coordinates."""
        return cast("np.ndarray", super().act(observation, training=training))


__all__ = [
    "LOG_STD_MAX",
    "LOG_STD_MIN",
    "PPOActor",
    "PPOCritic",
    "PPOHyperParams",
    "PPOModel",
    "clipped_surrogate_loss",
]
