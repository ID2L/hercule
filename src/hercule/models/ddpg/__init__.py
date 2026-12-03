"""Deep Deterministic Policy Gradient (Lillicrap et al., arXiv:1509.02971).

DDPG subclasses `OffPolicyReplayModel` directly and not `ContinuousActorCriticModel`.
That family holds TWIN critics and, by its own documented decision, no delayed copy
of the actor. DDPG needs the opposite on both counts: ONE critic, and a delayed copy
of the actor, because its learning target evaluates the successor with the delayed
actor and the delayed critic. Reusing the twin-critic scaffolding would mean carrying
a second critic that is trained, averaged, checkpointed and never read. Only
`ContinuousCritic` is reused from that package, since a single `Q(s, a)` estimator is
exactly what DDPG needs.

No public API of a Root Class Registry class changes: the ancestor's hook surface is
used as-is (`_build_networks`, `_build_optimizers`, `_select_action`, `_update`,
`_networks`, `_optimizers`, `_target_pairs`, `_extra_state`, `_load_extra_state`).

The same warning as for SAC applies: a wrong implementation of this algorithm still
trains and still produces a plausible curve. Bootstrapping from the live networks
instead of the delayed ones, masking on `truncated`, letting the actor objective step
the critic, or smoothing the delayed copies on the wrong clock all converge to
something, so each clause is pinned by its own test.
"""

import logging
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from typing import ClassVar, cast

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pydantic import Field, PrivateAttr

from hercule.config import HyperParameter, HyperParamsBase, ParameterValue
from hercule.environnements.spaces_checker import SpaceKind, check_space_is_box
from hercule.models.continuous_actor_critic import ContinuousCritic
from hercule.models.off_policy import Encoder, OffPolicyReplayModel


logger = logging.getLogger(__name__)


class DDPGHyperParams(HyperParamsBase):
    """Type-safe hyperparameters for DDPG.

    There is deliberately no `weight_decay`: Adam's weight decay adds an L2 term into
    the gradient, so any non-zero value would make the realised update differ from the
    critic and actor objectives this module pins exactly.

    `actor_preactivation_penalty` is an opt-in regulariser that is NOT part of the
    original paper: it keeps the actor's pre-tanh outputs small so `tanh` cannot
    saturate (a saturated actor has a zero gradient and cannot recover). It defaults
    to 0.0, which leaves the actor objective exactly as published.
    """

    actor_learning_rate: float = Field(default=1e-4, description="Learning rate for the actor")
    critic_learning_rate: float = Field(default=1e-3, description="Learning rate for the critic")
    discount_factor: float = Field(default=0.99, description="Discount factor (gamma)")
    tau: float = Field(default=0.005, gt=0.0, lt=1.0, description="Gradual averaging fraction for both delayed copies")
    batch_size: int = Field(default=256, description="Batch size for experience replay")
    replay_buffer_size: int = Field(default=100000, description="Size of experience replay buffer")
    step_modulo: int = Field(default=1, description="Environment steps between two gradient steps")
    learning_starts: int = Field(
        default=1000, description="Environment steps of uniform-random warmup before the policy takes over"
    )
    exploration_noise_std: float = Field(
        default=0.1,
        ge=0.0,
        description="Standard deviation of the Gaussian exploration noise, in NORMALISED action coordinates",
    )
    actor_preactivation_penalty: float = Field(
        default=0.0,
        ge=0.0,
        description=(
            "Coefficient lambda of an L2 penalty on the actor's PRE-tanh output, added to the actor loss as "
            "lambda * mean(pre ** 2). NOT part of the original paper; 0.0 (the default) disables it."
        ),
    )
    frame_stack: int = Field(
        default=0,
        ge=0,
        description=(
            "Number of PREVIOUS observations concatenated to the current one "
            "(0 = current frame only; 3 = current plus the 3 preceding, i.e. 4 frames)."
        ),
    )
    seed: int = Field(default=42, description="Random seed")


class DeterministicTanhActor(nn.Module):
    """A deterministic policy: `Encoder` then one head, squashed by `tanh`.

    The output is in the NORMALISED `[-1, 1]` coordinates; the map onto the
    environment's own bounds happens only in the model's action selection.
    """

    def __init__(self, observation_shape: tuple[int, ...], action_dimensions: int) -> None:
        """
        Args:
            observation_shape: Stacked observation shape.
            action_dimensions: Size of the continuous action vector.
        """
        super().__init__()
        self.encoder = Encoder(observation_shape)
        self.head = nn.Linear(self.encoder.output_size, action_dimensions)

    def pre_activation(self, observation: torch.Tensor) -> torch.Tensor:
        """Return the head's output BEFORE the `tanh` squashing, shaped `(batch, d)`."""
        return self.head(self.encoder(observation))

    def forward(self, observation: torch.Tensor) -> torch.Tensor:
        """Return the action in `[-1, 1]`, shaped `(batch, d)`."""
        return torch.tanh(self.pre_activation(observation))


class DDPGModel(OffPolicyReplayModel[DDPGHyperParams]):
    """DDPG: one critic, a deterministic actor, and a delayed copy of each."""

    model_name: ClassVar[str] = "ddpg"
    hyperparams_class: ClassVar[type[HyperParamsBase]] = DDPGHyperParams
    supported_spaces: ClassVar[frozenset[tuple[SpaceKind, SpaceKind]]] = frozenset({(SpaceKind.BOX, SpaceKind.BOX)})

    _actor: DeterministicTanhActor | None = PrivateAttr(default=None)
    _critic: ContinuousCritic | None = PrivateAttr(default=None)
    _actor_target: DeterministicTanhActor | None = PrivateAttr(default=None)
    _critic_target: ContinuousCritic | None = PrivateAttr(default=None)
    _actor_optimizer: optim.Optimizer | None = PrivateAttr(default=None)
    _critic_optimizer: optim.Optimizer | None = PrivateAttr(default=None)

    @property
    def _action_dimensions(self) -> int:
        """Size of the continuous action vector."""
        return int(np.prod(self._action_space.shape))

    def configure(self, env: gym.Env, hyperparameters: dict[str, ParameterValue]) -> bool:
        """
        Configure DDPG for one continuous-action environment.

        Returns:
            True on success; False when the action space is not a `Box`.
        """
        if not check_space_is_box(env.action_space):
            logger.error(f"DDPG requires a Box action space, got {type(env.action_space)}")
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
        """Live actor, live critic, then both delayed copies.

        The order is observable: layer constructors draw from torch's seeded RNG.
        The delayed copies are CONSTRUCTED fresh and then overwritten from the live
        networks, so their constructors' draws still advance the RNG exactly as for
        any other network. Nothing is shared between the four.
        """
        shape = self._stacked_observation_shape
        dimensions = self._action_dimensions

        self._actor = DeterministicTanhActor(shape, dimensions)
        self._critic = ContinuousCritic(shape, dimensions)
        self._actor_target = DeterministicTanhActor(shape, dimensions)
        self._critic_target = ContinuousCritic(shape, dimensions)

        self._actor_target.load_state_dict(self._actor.state_dict())
        self._critic_target.load_state_dict(self._critic.state_dict())

        # Half of the mechanism by which the target cannot leak gradient; the other
        # half is computing it under `torch.no_grad()`.
        for delayed in (self._actor_target, self._critic_target):
            delayed.eval()
            for parameter in delayed.parameters():
                parameter.requires_grad = False

    def _build_optimizers(self) -> None:
        """One Adam per trained network, each with its own learning rate."""
        typed_params = self.get_hyperparameters()
        self._actor_optimizer = optim.Adam(self._actor.parameters(), lr=typed_params.actor_learning_rate)
        self._critic_optimizer = optim.Adam(self._critic.parameters(), lr=typed_params.critic_learning_rate)

    def _networks(self) -> Mapping[str, nn.Module]:
        """Every module whose weights must survive a resume, delayed copies included."""
        if self._actor is None:
            return {}
        return {
            "actor": self._actor,
            "critic": self._critic,
            "actor_target": self._actor_target,
            "critic_target": self._critic_target,
        }

    def _optimizers(self) -> Mapping[str, optim.Optimizer]:
        """Every optimizer whose state must survive a resume."""
        if self._actor_optimizer is None:
            return {}
        return {"actor": self._actor_optimizer, "critic": self._critic_optimizer}

    def _target_pairs(self) -> Iterator[tuple[nn.Module, nn.Module]]:
        """`(live, delayed)` pairs: both the actor and the critic have one."""
        if self._actor is None or self._actor_target is None:
            return iter(())
        return iter(((self._actor, self._actor_target), (self._critic, self._critic_target)))

    def _select_action(self, observation: np.ndarray, training: bool) -> tuple[np.ndarray, np.ndarray]:
        """
        Choose an action, and say how it should be stored.

        During warmup, training draws uniformly in the normalised cube. Afterwards the
        actor's output gets Gaussian noise (in normalised coordinates) and is clipped
        back to `[-1, 1]`. Evaluation is the bare actor output and consumes no random
        stream.

        Returns:
            `(env_action, normalised_action)`.
        """
        if self._actor is None:
            msg = "Model not configured. Call configure() first."
            raise ValueError(msg)

        typed_params = self.get_hyperparameters()
        if training and self._step_count < typed_params.learning_starts:
            normalised = self._rng.uniform(-1.0, 1.0, size=self._action_dimensions).astype(np.float32)
            return self.to_env_action(normalised), normalised

        observation_tensor = self._as_network_input(self._to_frame(observation)).unsqueeze(0)
        self._actor.eval()
        with torch.no_grad():
            action = self._actor(observation_tensor)
        self._actor.train()

        normalised = action.squeeze(0).cpu().numpy().astype(np.float32)
        if training:
            noise = self._rng.normal(0.0, typed_params.exploration_noise_std, size=self._action_dimensions)
            normalised = np.clip(normalised + noise, -1.0, 1.0).astype(np.float32)
        return self.to_env_action(normalised), normalised

    def _ready_to_update(self) -> bool:
        """No gradient step before the warmup is over."""
        return super()._ready_to_update() and self._step_count >= self.get_hyperparameters().learning_starts

    def _update(self, batch: list) -> None:
        """One gradient step: critic, then actor, then both delayed copies.

        The delayed copies advance once per **gradient** step, here and not in the
        ancestor's per-environment-step hook, because the two clocks differ whenever
        `step_modulo > 1`.
        """
        typed_params = self.get_hyperparameters()

        observations = self._as_network_input(np.array([s for s, _, _, _, _, _ in batch]))
        actions = torch.as_tensor(np.array([a for _, a, _, _, _, _ in batch], dtype=np.float32), device=self._device)
        rewards = torch.as_tensor(np.array([r for _, _, r, _, _, _ in batch], dtype=np.float32), device=self._device)
        next_observations = self._as_network_input(np.array([ns for _, _, _, ns, _, _ in batch]))
        # `terminated` alone, never `truncated`: a time-limit cut-off is not an MDP
        # terminal state, so its successor still has value and must keep contributing
        # the bootstrap term. Pendulum-v1 truncates on EVERY episode and never
        # terminates, so collapsing the two would train against a wrong target always.
        terminated = torch.as_tensor(np.array([t for _, _, _, _, t, _ in batch], dtype=np.float32), device=self._device)

        target = self._learning_target(rewards, next_observations, terminated, typed_params.discount_factor)
        self._update_critic(observations, actions, target)
        self._update_actor(observations)
        self._polyak_update(typed_params.tau)

    def _learning_target(
        self, rewards: torch.Tensor, next_observations: torch.Tensor, terminated: torch.Tensor, discount: float
    ) -> torch.Tensor:
        """
        `r + gamma * (1 - terminated) * Q_target(s', mu_target(s'))`.

        Both networks are the DELAYED copies, and the computation is under
        `no_grad`, so the target is a constant for learning.
        """
        with torch.no_grad():
            next_actions = self._actor_target(next_observations)
            next_value = self._critic_target(next_observations, next_actions)
            return rewards + discount * (1.0 - terminated) * next_value

    def _update_critic(self, observations: torch.Tensor, actions: torch.Tensor, target: torch.Tensor) -> None:
        """Regress the critic toward the target, at the **stored** action."""
        loss = nn.functional.mse_loss(self._critic(observations, actions), target)
        self._critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._critic_optimizer.step()

    def _update_actor(self, observations: torch.Tensor) -> None:
        """Ascend `Q(s, mu(s))`, confined to the actor's parameters.

        The critic is frozen for the duration, so the actor's objective deposits no
        gradient on it, and the critic's optimizer is never stepped by it.

        When `actor_preactivation_penalty` (lambda) is above zero, `lambda * mean(pre ** 2)`
        is added to the loss, `pre` being the actor's output before `tanh`. This is NOT
        part of the original paper; it stops `tanh` saturating, where its gradient
        vanishes and the actor can never recover. At 0.0 the loss is exactly the paper's.
        """
        penalty = self.get_hyperparameters().actor_preactivation_penalty
        with self._frozen_critic():
            pre = self._actor.pre_activation(observations)
            loss = -self._critic(observations, torch.tanh(pre)).mean()
            if penalty > 0.0:
                loss = loss + penalty * pre.pow(2).mean()
            self._actor_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self._actor_optimizer.step()

    @contextmanager
    def _frozen_critic(self) -> Iterator[None]:
        """Stop gradients accumulating on the live critic for the duration of a block."""
        parameters = list(self._critic.parameters())
        for parameter in parameters:
            parameter.requires_grad = False
        try:
            yield
        finally:
            for parameter in parameters:
                parameter.requires_grad = True

    def _polyak_update(self, tau: float) -> None:
        """Move each delayed copy a fraction `tau` toward its live counterpart.

        `delayed = (1 - tau) * delayed + tau * live`, for the actor and the critic,
        once per gradient step.
        """
        with torch.no_grad():
            for live, delayed in self._target_pairs():
                for live_parameter, delayed_parameter in zip(live.parameters(), delayed.parameters(), strict=True):
                    delayed_parameter.mul_(1.0 - tau).add_(live_parameter, alpha=tau)

    # ---------------------------------------------------------------- checkpoint

    def _extra_state(self) -> dict:
        """The values the network shapes depend on."""
        typed_params = self.get_hyperparameters()
        return {
            "frame_stack": typed_params.frame_stack,
            "observation_shape": list(self._stacked_observation_shape),
        }

    def _load_extra_state(self, model_data: dict) -> None:
        """Rebuild the networks first if the checkpoint's frame stack differs."""
        saved_stack = model_data.get("frame_stack")
        if saved_stack is not None and self._observation_space is not None:
            typed_params = self.get_hyperparameters()
            if int(saved_stack) != typed_params.frame_stack:
                logger.info(f"Saved model was trained with frame_stack={saved_stack}, rebuilding networks")
                typed_params.frame_stack = int(saved_stack)
                self.hyperparameters = [HyperParameter(key=k, value=v) for k, v in typed_params.to_dict().items()]
                self._rebuild_from_spaces()

    def load_from_dict(self, model_data: dict) -> None:
        """Load a trained DDPG model from a dictionary, for `hercule play`."""
        self._import(model_data)
        logger.info(f"Loaded {self.model_name} model from dictionary")

    def act(self, observation: np.ndarray, training: bool = False) -> np.ndarray:
        """Choose an action in the environment's coordinates."""
        return cast("np.ndarray", super().act(observation, training=training))


__all__ = ["DDPGHyperParams", "DDPGModel", "DeterministicTanhActor"]
