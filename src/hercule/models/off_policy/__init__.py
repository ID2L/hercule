"""Shared scaffolding for off-policy, replay-based models.

`OffPolicyReplayModel` owns what every model learning from a stored history of
transitions needs on top of `EpisodicModelBase`: the episode loop, the replay
store, the update cadence and the delayed-copy synchronisation. A concrete
algorithm supplies its networks, its action selection, its learning update, and
the handful of hooks listed below.

The two load-bearing properties of this family (network construction order is
observable behaviour; `state_dict` keys are attribute paths) are documented in
`hercule.models.episodic`.
"""

import random
from abc import ABC, abstractmethod
from collections import deque
from collections.abc import Iterable
from typing import ClassVar, Generic

import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
from pydantic import PrivateAttr

from hercule.config import ParameterValue
from hercule.models import HyperParamsType
from hercule.models.episodic import EpisodicModelBase
from hercule.models.epoch_result import EpochResult


class Encoder(nn.Module):
    """Feature extractor: MLP for a vector observation, CNN for an image.

    The layers live in one `nn.Sequential` named `layers`, built eagerly in the
    constructor. Both choices are deliberate: a lazily built encoder would move
    parameter construction out of `configure()` to an arbitrary later point, which
    changes when torch's RNG is drawn from, and a differently named or nested
    container would rename every key in every stored checkpoint.
    """

    def __init__(self, observation_shape: tuple[int, ...]) -> None:
        """
        Build the extractor for one observation shape.

        Args:
            observation_shape: The stacked observation shape, e.g. `(4,)` for a
                vector or `(96, 96, 12)` for four stacked RGB frames.
        """
        super().__init__()
        self.observation_shape = tuple(observation_shape)

        if len(self.observation_shape) == 3:
            self._build_cnn()
        elif len(self.observation_shape) == 1:
            self._build_mlp(self.observation_shape[0], flatten=False)
        else:
            # PRE-EXISTING defect, fixed here: a rank other than 1 or 3 (e.g. a
            # multi-axis Box observation of shape (2, 2)) sized its input from
            # int(np.prod(observation_shape)) but forward() passed the tensor
            # straight into the Linear stack without flattening it, so a batch
            # arrived as (batch, 2, 2) against a Linear expecting 4 features.
            # nn.Flatten() has no parameters -- it draws nothing from torch's
            # RNG -- but it DOES occupy an index in the Sequential, so it is
            # added ONLY on this path: the rank-1 path above and the rank-3 CNN
            # path in _build_cnn() must keep their exact existing layer indices,
            # which the determinism tests and the checkpoint key migration tables
            # (_VECTOR_KEY_MIGRATION / _IMAGE_KEY_MIGRATION) both pin.
            self._build_mlp(int(np.prod(self.observation_shape)), flatten=True)

    def _build_mlp(self, input_size: int, flatten: bool) -> None:
        """Two hidden layers, matching the shape this project has always used."""
        layers: list[nn.Module] = []
        if flatten:
            layers.append(nn.Flatten())
        layers.extend(
            [
                nn.Linear(input_size, 128),
                nn.ReLU(),
                nn.Linear(128, 128),
                nn.ReLU(),
            ]
        )
        self.layers = nn.Sequential(*layers)
        self.output_size = 128

    def _build_cnn(self) -> None:
        """The DQN-paper convolutional stack, followed by one dense layer.

        The convolutions are constructed first, then the flattened size is measured
        by a forward pass of zeros -- which draws nothing from any RNG -- and only
        then is the dense layer constructed. That sequence is the one this project's
        checkpoints were written under and must not be reordered.
        """
        height, width, channels = self.observation_shape
        convolutions = [
            nn.Conv2d(channels, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
        ]
        with torch.no_grad():
            probe = nn.Sequential(*convolutions)(torch.zeros(1, channels, height, width))
            flattened_size = int(np.prod(probe.shape[1:]))

        self.layers = nn.Sequential(
            *convolutions,
            nn.Flatten(),
            nn.Linear(flattened_size, 512),
            nn.ReLU(),
        )
        self.output_size = 512

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode a batch of observations, moving channels first for an image."""
        if len(self.observation_shape) == 3 and x.dim() == 4:
            # (batch, H, W, C) -> (batch, C, H, W)
            if x.shape[1] == self.observation_shape[0] and x.shape[3] == self.observation_shape[2]:
                x = x.permute(0, 3, 1, 2)
        return self.layers(x)


class ExperienceReplayBuffer:
    """Stored transitions, sampled uniformly.

    `terminated` and `truncated` are kept separate rather than collapsed into one
    `done` flag, because they mean different things to a learning target:
    `terminated` is a genuine MDP terminal state and must zero the bootstrap term,
    while `truncated` is an external time limit whose successor state still has
    value and must not.

    The action is stored as whatever the model chose to store -- an index for a
    discrete model, an array for a continuous one -- so collation stacks rather
    than assuming a scalar.
    """

    def __init__(self, capacity: int) -> None:
        """
        Args:
            capacity: Maximum number of transitions retained.
        """
        self.buffer: deque = deque(maxlen=capacity)
        self.capacity = capacity

    def push(
        self,
        state: np.ndarray,
        action: int | np.ndarray,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
        truncated: bool,
    ) -> None:
        """Append one transition."""
        self.buffer.append((state, action, reward, next_state, terminated, truncated))

    def sample(self, batch_size: int) -> list[tuple[np.ndarray, int | np.ndarray, float, np.ndarray, bool, bool]]:
        """Sample uniformly without replacement, capped at the buffer's size."""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self) -> int:
        """Number of transitions currently stored."""
        return len(self.buffer)


class OffPolicyReplayModel(EpisodicModelBase[HyperParamsType], ABC, Generic[HyperParamsType]):
    """Abstract base for models that learn from a replay buffer.

    Subclasses implement `_build_networks`, `_build_optimizers`, `_select_action`,
    `_update`, `_networks` and `_optimizers`. Everything else has a default.
    """

    # Bumped whenever the payload shape of `_export()` changes. Version 3 turned
    # `optimizer_state_b64` into a name-keyed mapping, because a model may now hold
    # several optimizers where the deep model held one. `_import()` keeps reading
    # every earlier version, so a checkpoint already on disk never breaks.
    _CHECKPOINT_FORMAT_VERSION: ClassVar[int] = 3

    _replay_buffer: ExperienceReplayBuffer | None = PrivateAttr(default=None)

    def configure(self, env: gym.Env, hyperparameters: dict[str, ParameterValue]) -> bool:
        """
        Prepare the model for one environment, then create the replay buffer.

        Buffer creation draws from no random stream, so doing it after the base
        configuration changes nothing.
        """
        if not super().configure(env, hyperparameters):
            return False
        self._replay_buffer = ExperienceReplayBuffer(self.get_hyperparameters().replay_buffer_size)
        return True

    def run_epoch(self, train_mode: bool = False) -> EpochResult:
        """
        Run one episode.

        Two orderings below are load-bearing. `begin_episode()` precedes priming,
        because it CLEARS the histories -- priming first and clearing second wipes
        the primed history and leaves every subsequent stacked observation short.
        And `push()` sits inside the training branch, because hoisting it out would
        write greedy evaluation transitions into the replay buffer, which the next
        training epoch would then sample.

        Args:
            train_mode: Whether to store transitions and take gradient steps.

        Returns:
            The episode's reward, length and how it ended.
        """
        env = self.check_environment_or_raise()

        observation = self._reset_environment(env)

        episode_reward = 0.0
        episode_length = 0
        done = False
        truncated = False

        self.begin_episode()
        obs = self._prime(self._frames, self._to_frame(observation))

        while not done:
            env_action, stored_action = self._select_action(obs, training=train_mode)
            next_observation, reward, terminated, truncated, _ = env.step(env_action)
            done = terminated or truncated
            episode_reward += float(reward)
            episode_length += 1

            self._frames.append(self._to_frame(next_observation))
            next_obs = self._stack(self._frames)

            if train_mode:
                # `terminated` and `truncated` are kept separate here (not collapsed
                # into `done`, used above only to decide whether the loop stops): a
                # learning target must zero its bootstrap term on a genuine terminal
                # state but NOT on a truncation.
                if self._replay_buffer is not None:
                    self._replay_buffer.push(
                        obs.copy(), stored_action, float(reward), next_obs.copy(), terminated, truncated
                    )

                self._on_training_step()
                self._step_count += 1

                if self._ready_to_update() and self._replay_buffer is not None:
                    self._update(self._replay_buffer.sample(self.get_hyperparameters().batch_size))

                # Synchronisation is on its own period and is deliberately NOT
                # chained to whether a gradient step was taken: at step_modulo > 1
                # the two clocks differ, and coupling them would silently multiply
                # the configured interval.
                self._sync_targets()

            obs = next_obs

        if train_mode:
            self._epoch_count += 1

        return EpochResult(
            reward=float(episode_reward),
            steps_number=episode_length,
            final_state="truncated" if truncated else "terminated",
        )

    # --------------------------------------------------------------------- hooks

    @abstractmethod
    def _update(self, batch: list) -> None:
        """Take one gradient step from a sampled batch."""

    def _ready_to_update(self) -> bool:
        """Whether this environment step should also be a gradient step."""
        typed_params = self.get_hyperparameters()
        return (
            self._replay_buffer is not None
            and self._step_count % typed_params.step_modulo == 0
            and len(self._replay_buffer) >= typed_params.batch_size
        )

    def _on_training_step(self) -> None:
        """Advance whatever per-step state the model keeps. No-op by default.

        Deliberately not named for exploration: the ancestor makes no claim about
        what a subclass advances here, which is what keeps it compatible with a
        model that has no exploration schedule at all.
        """

    def _target_pairs(self) -> Iterable[tuple[nn.Module, nn.Module]]:
        """`(live, delayed)` module pairs for the default hard-copy. Empty by default."""
        return ()

    def _target_sync_interval(self) -> int | None:
        """Environment steps between hard copies, or None to never hard-copy."""
        return None

    def _sync_targets(self) -> None:
        """Hard-copy each declared pair on its interval. Called once per env step.

        `None` means never, and is the only value special-cased. Any other value
        goes straight into the modulo, deliberately: a subclass that declares an
        interval of `0` gets the `ZeroDivisionError` it would have got before this
        scaffolding existed, and a negative one keeps synchronising on the steps
        Python's modulo says it should. Swallowing either would be a behaviour
        change on an input nothing validates against, and this hook is on the path
        a bit-identity requirement covers.
        """
        interval = self._target_sync_interval()
        if interval is None or self._step_count % interval != 0:
            return
        for live, delayed in self._target_pairs():
            delayed.load_state_dict(live.state_dict())

    def _import_unversioned(self, model_data: dict) -> None:
        """Restore the pre-006 payload: one list-encoded online network."""
        if "q_network_state_dict" in model_data:
            self._import_legacy(model_data["q_network_state_dict"])
            self._needs_seeded_reset = False

    def _import_legacy(self, encoded_state_dict: dict) -> None:
        """Load the pre-006 format: one list-encoded network, nothing else.

        Its keys are the old attribute paths too, so they go through the same
        migration a version-2 payload does. A legacy branch that loaded them
        verbatim would fail against the current modules, which is the opposite of
        the compatibility it exists to provide.
        """
        state_dict = {
            key: torch.tensor(value, dtype=torch.float32) if isinstance(value, list) else value
            for key, value in encoded_state_dict.items()
        }
        self._load_legacy_networks(self._migrate_parameter_keys(state_dict, "online"))

    def _load_legacy_networks(self, state_dict: dict) -> None:
        """Place a single migrated legacy state dict. Subclass-specific by nature."""


__all__ = ["Encoder", "ExperienceReplayBuffer", "OffPolicyReplayModel"]
