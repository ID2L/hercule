"""Twin Delayed DDPG (Fujimoto et al., arXiv:1802.09477).

TD3 is DDPG plus three changes: clipped double Q-learning (two critics, the target
takes the smaller delayed one), delayed policy updates (the actor and every delayed
copy move once every `policy_delay` critic updates) and target policy smoothing
(clipped Gaussian noise on the delayed actor's action inside the target).

Decision D1 (see `specs/009-td3/spec.md`): `TD3Model` SUBCLASSES `DDPGModel` and DDPG is
left untouched. Construction order is observable (every `nn.Linear` draws from the
seeded torch RNG), and `_import_networks()` silently skips a network name a payload
lacks, so restructuring DDPG under a shared base would either change DDPG's seeded
initial weights or load every existing DDPG checkpoint with a random critic. Here every
TD3 change is additive: `super()._build_networks()` runs first, so the first four
networks are built in exactly DDPG's order, and the second critic pair comes after.

No public API of a Root Class Registry class changes.
"""

import logging
from collections.abc import Iterator, Mapping
from typing import ClassVar, cast

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from pydantic import Field, PrivateAttr

from hercule.config import HyperParamsBase
from hercule.environnements.spaces_checker import SpaceKind
from hercule.models.continuous_actor_critic import ContinuousCritic
from hercule.models.ddpg import DDPGHyperParams, DDPGModel


logger = logging.getLogger(__name__)


class TD3HyperParams(DDPGHyperParams):
    """Type-safe hyperparameters for TD3: DDPG's, plus delay and smoothing."""

    actor_learning_rate: float = Field(default=3e-4, description="Learning rate for the actor")
    critic_learning_rate: float = Field(default=3e-4, description="Learning rate for both critics")
    policy_delay: int = Field(
        default=2, ge=1, description="Critic updates between two actor updates (and delayed-copy updates)"
    )
    target_policy_noise: float = Field(
        default=0.2,
        ge=0.0,
        description="Std of the Gaussian noise added to the delayed actor's action in the target (normalised units)",
    )
    target_noise_clip: float = Field(
        default=0.5, ge=0.0, description="Bound on the target smoothing noise, in normalised action coordinates"
    )


class TD3Model(DDPGModel):
    """TD3: DDPG with twin critics, delayed policy updates and target policy smoothing."""

    model_name: ClassVar[str] = "td3"
    hyperparams_class: ClassVar[type[HyperParamsBase]] = TD3HyperParams
    supported_spaces: ClassVar[frozenset[tuple[SpaceKind, SpaceKind]]] = frozenset({(SpaceKind.BOX, SpaceKind.BOX)})

    _critic_2: ContinuousCritic | None = PrivateAttr(default=None)
    _critic_2_target: ContinuousCritic | None = PrivateAttr(default=None)
    _critic_2_optimizer: optim.Optimizer | None = PrivateAttr(default=None)
    _gradient_step_count: int = PrivateAttr(default=0)

    def _td3_params(self) -> TD3HyperParams:
        """The typed hyperparameters as TD3's own class (the generic parameter says DDPG's)."""
        return cast("TD3HyperParams", self.get_hyperparameters())

    # --------------------------------------------------------------------- hooks

    def _build_networks(self) -> None:
        """DDPG's four networks first, then the second critic and its delayed copy.

        Order is observable (seeded RNG draws in the constructors): DDPG's networks
        come first so their initial weights equal DDPG's for the same seed. Also
        resets the gradient-step counter, since this runs on every fresh configure.
        """
        super()._build_networks()

        shape = self._stacked_observation_shape
        dimensions = self._action_dimensions
        self._critic_2 = ContinuousCritic(shape, dimensions)
        self._critic_2_target = ContinuousCritic(shape, dimensions)
        self._critic_2_target.load_state_dict(self._critic_2.state_dict())
        self._critic_2_target.eval()
        for parameter in self._critic_2_target.parameters():
            parameter.requires_grad = False

        self._gradient_step_count = 0

    def _build_optimizers(self) -> None:
        """DDPG's two optimizers, plus an Adam for the second critic."""
        super()._build_optimizers()
        self._critic_2_optimizer = optim.Adam(self._critic_2.parameters(), lr=self._td3_params().critic_learning_rate)

    def _networks(self) -> Mapping[str, nn.Module]:
        """DDPG's four networks plus the second critic and its delayed copy."""
        if self._actor is None:
            return {}
        return {
            **super()._networks(),
            "critic_2": self._critic_2,
            "critic_2_target": self._critic_2_target,
        }

    def _optimizers(self) -> Mapping[str, optim.Optimizer]:
        """DDPG's actor and critic optimizers plus the second critic's."""
        if self._actor_optimizer is None:
            return {}
        return {**super()._optimizers(), "critic_2": self._critic_2_optimizer}

    def _target_pairs(self) -> Iterator[tuple[nn.Module, nn.Module]]:
        """`(live, delayed)` pairs: actor, critic and critic_2."""
        if self._actor is None or self._actor_target is None:
            return iter(())
        return iter((*super()._target_pairs(), (self._critic_2, self._critic_2_target)))

    def _update(self, batch: list) -> None:
        """One gradient step: both critics every time, actor and delayed copies every `policy_delay`-th.

        DDPG's `_update` is replaced as a whole because it steps the actor and the
        delayed copies unconditionally.
        """
        typed_params = self._td3_params()

        observations = self._as_network_input(np.array([s for s, _, _, _, _, _ in batch]))
        actions = torch.as_tensor(np.array([a for _, a, _, _, _, _ in batch], dtype=np.float32), device=self._device)
        rewards = torch.as_tensor(np.array([r for _, _, r, _, _, _ in batch], dtype=np.float32), device=self._device)
        next_observations = self._as_network_input(np.array([ns for _, _, _, ns, _, _ in batch]))
        # `terminated` alone, never `truncated` (see DDPG): a time-limit cut-off keeps its bootstrap.
        terminated = torch.as_tensor(np.array([t for _, _, _, _, t, _ in batch], dtype=np.float32), device=self._device)

        self._gradient_step_count += 1

        target = self._learning_target(rewards, next_observations, terminated, typed_params.discount_factor)
        self._update_critic(observations, actions, target)
        self._update_critic_2(observations, actions, target)

        if self._gradient_step_count % typed_params.policy_delay == 0:
            self._update_actor(observations)
            self._polyak_update(typed_params.tau)

    def _learning_target(
        self, rewards: torch.Tensor, next_observations: torch.Tensor, terminated: torch.Tensor, discount: float
    ) -> torch.Tensor:
        """
        `r + gamma * (1 - terminated) * min(Q1_target, Q2_target)(s', a')`.

        `a' = clamp(mu_target(s') + clamp(sigma * eps, -c, c), -1, 1)`, with `eps` drawn
        from torch's (checkpointed) global RNG. With `sigma == 0` nothing is drawn.
        Everything is a delayed copy and runs under `no_grad`.
        """
        typed_params = self._td3_params()
        with torch.no_grad():
            next_actions = self._actor_target(next_observations)
            sigma = typed_params.target_policy_noise
            if sigma > 0.0:
                clip = typed_params.target_noise_clip
                noise = (torch.randn_like(next_actions) * sigma).clamp(-clip, clip)
                next_actions = (next_actions + noise).clamp(-1.0, 1.0)
            next_value = torch.min(
                self._critic_target(next_observations, next_actions),
                self._critic_2_target(next_observations, next_actions),
            )
            return rewards + discount * (1.0 - terminated) * next_value

    def _update_critic_2(self, observations: torch.Tensor, actions: torch.Tensor, target: torch.Tensor) -> None:
        """Regress the second critic toward the same target, with its own optimizer."""
        loss = nn.functional.mse_loss(self._critic_2(observations, actions), target)
        self._critic_2_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self._critic_2_optimizer.step()

    # ---------------------------------------------------------------- checkpoint

    def _extra_state(self) -> dict:
        """DDPG's shape-defining values plus the counter that drives the policy delay."""
        return {**super()._extra_state(), "gradient_step_count": self._gradient_step_count}

    def _load_extra_state(self, model_data: dict) -> None:
        """DDPG's restore first (it may rebuild the networks), then the delay counter."""
        super()._load_extra_state(model_data)
        if "gradient_step_count" in model_data:
            self._gradient_step_count = int(model_data["gradient_step_count"])

    def _import(self, model_data: dict) -> None:
        """Refuse a payload that is not a TD3 checkpoint, then restore it.

        `_import_networks()` silently skips a network the payload lacks, so a DDPG
        checkpoint would otherwise load with a randomly initialised second critic.
        """
        saved_name = model_data.get("model_name")
        if saved_name is not None and saved_name != self.model_name:
            msg = f"Cannot load a '{saved_name}' checkpoint into a '{self.model_name}' model"
            raise ValueError(msg)
        if "networks_b64" in model_data:
            missing = [n for n in ("critic_2", "critic_2_target") if n not in model_data["networks_b64"]]
            if missing:
                msg = f"Not a TD3 checkpoint: networks {missing} are missing from the payload"
                raise ValueError(msg)
        super()._import(model_data)


__all__ = ["TD3HyperParams", "TD3Model"]
