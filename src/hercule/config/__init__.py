"""Configuration module for Hercule reinforcement learning framework."""

import itertools
import json
import re
from pathlib import Path
from typing import Final

import yaml
from pydantic import BaseModel, Field, field_validator


# Type alias for hyperparameter values
ParameterValue = str | int | float | bool | None | list[str] | list[int] | list[float] | list[bool]

config_file_name: Final = "config.yaml"


class HyperParamsBase(BaseModel):
    """
    Base class for model hyperparameters.

    All model-specific hyperparameter classes should inherit from this class.
    This provides a common interface while allowing type-safe hyperparameters.
    """

    def to_dict(self) -> dict[str, ParameterValue]:
        """Convert hyperparameters to dictionary format."""
        return {k: v for k, v in self.model_dump().items() if v is not None}


class HyperParameter(BaseModel):
    """Represents a hyperparameter with key-value pair."""

    key: str = Field(..., description="Hyperparameter name")
    value: ParameterValue = Field(..., description="Hyperparameter value")


class BaseConfig(BaseModel):
    """Base configuration class for models and environments."""

    name: str = Field(..., description="Component name")
    hyperparameters: list[HyperParameter] = Field(
        default_factory=list, description="List of hyperparameters for this component"
    )

    def get_hyperparameters_dict(self) -> dict[str, ParameterValue]:
        """Get hyperparameters as a dictionary."""
        return {hp.key: hp.value for hp in self.hyperparameters}

    def expand_variants(self) -> list["BaseConfig"]:
        """
        Generate all variants of this configuration by expanding lists in hyperparameter values.

        If any hyperparameter value is a list, this method generates all combinations
        using the cartesian product of all list values.

        Returns:
            List of BaseConfig instances, each with scalar hyperparameter values.
            If no lists are present, returns a list containing only self.
        """
        # Check if any hyperparameter has a list value
        has_lists = any(isinstance(hp.value, list) for hp in self.hyperparameters)

        if not has_lists:
            # No lists, return self as a single variant
            return [self]

        # Build lists of values for each hyperparameter
        # Single values are wrapped in a list for itertools.product
        value_lists = []
        param_keys = []

        for hp in self.hyperparameters:
            param_keys.append(hp.key)
            if isinstance(hp.value, list):
                value_lists.append(hp.value)
            else:
                value_lists.append([hp.value])

        # Generate all combinations using cartesian product
        variants = []
        for combination in itertools.product(*value_lists):
            # Create a new list of HyperParameter with scalar values
            new_hyperparameters = [
                HyperParameter(key=key, value=value) for key, value in zip(param_keys, combination, strict=True)
            ]
            # Create a new config instance with these hyperparameters
            # model_copy keeps the subclass and its other fields (e.g. an environment's entry_point)
            variants.append(self.model_copy(update={"hyperparameters": new_hyperparameters}))

        return variants

    def get_hyperparameters_signature(self) -> str:
        """
        Generate a short signature from hyperparameters.

        Returns a string composed of the first three letters of each word in the hyperparameter name
        (split on non-alphanumeric characters) followed by its value, sorted alphabetically by
        parameter name, separated by "_".

        Note: This method expects scalar values only. Lists should be expanded using expand_variants()
        before calling this method.
        """
        if not self.hyperparameters:
            return "default"

        # Sort hyperparameters alphabetically by key
        sorted_params = sorted(self.hyperparameters, key=lambda hp: hp.key)

        signature_parts = []
        for hp in sorted_params:
            # Check for lists (should not happen after expand_variants())
            if isinstance(hp.value, list):
                raise ValueError(
                    f"Cannot generate signature for list value in hyperparameter '{hp.key}'. "
                    "Lists must be expanded using expand_variants() first."
                )

            # Split parameter name on non-alphanumeric characters
            words = re.split(r"[^a-zA-Z0-9]", hp.key)
            # Filter out empty strings and get first 3 letters of each word
            param_prefix = ("_").join([word[:3] for word in words if word])

            # Convert value to string and add to signature
            signature_parts.append(f"{param_prefix}_{hp.value}")

        return "__".join(signature_parts)


class ModelConfig(BaseConfig):
    """Configuration for a specific model."""

    name: str = Field(..., description="Model name (subdirectory name in src/hercule/models)")


class ActionDiscretizationConfig(BaseModel):
    """Discretization of a continuous (Box) action space into a Discrete one, applied by Hercule as a wrapper."""

    bins: int | list[int] = Field(
        ...,
        description="Number of evenly spaced values per action dimension (one int for every dimension, or one per "
        "dimension). The resulting Discrete space has the product of the bins as its size.",
    )

    @field_validator("bins")
    @classmethod
    def validate_bins(cls, v: int | list[int]) -> int | list[int]:
        """Each dimension needs at least its two bounds."""
        values = v if isinstance(v, list) else [v]
        if not values or any(b < 2 for b in values):
            raise ValueError(f"bins must be >= 2 for every action dimension, got {v}")
        return v

    def get_signature(self) -> str:
        """Short directory-friendly signature, e.g. ``act_dis_5x5``."""
        values = self.bins if isinstance(self.bins, list) else [self.bins]
        return "act_dis_" + "x".join(str(b) for b in values)


class EnvironmentConfig(BaseConfig):
    """Configuration for a specific environment.

    A built-in Gymnasium environment only needs ``name``. A custom environment additionally declares the class to
    instantiate (``entry_point``) and, if its module is not importable as-is, the directories to put on
    ``sys.path`` (``python_path``); Hercule then registers ``name`` in the Gymnasium registry before creating it.
    ``hyperparameters`` are passed to ``gym.make`` (hence to the environment constructor) either way.
    """

    name: str = Field(..., description="Environment name (Gymnasium environment ID)")
    entry_point: str | None = Field(
        default=None,
        description="Custom environment class as 'module.path:ClassName'; registers `name` in Gymnasium",
    )
    python_path: list[Path] = Field(
        default_factory=list,
        description="Directories added to sys.path before importing the entry point (relative to the YAML file)",
    )
    action_discretization: ActionDiscretizationConfig | None = Field(
        default=None, description="Discretize a continuous action space so discrete-action models can use it"
    )
    test_hyperparameters: list[HyperParameter] = Field(
        default_factory=list,
        description="Overrides of `hyperparameters`, key by key, used during the test phase only (e.g. evaluate on "
        "circuits never seen in training). Scalar values only: they are not expanded into variants.",
    )

    @field_validator("test_hyperparameters")
    @classmethod
    def validate_test_hyperparameters(cls, v: list[HyperParameter]) -> list[HyperParameter]:
        """Test overrides are one configuration, not a grid, and each key is overridden once."""
        keys = [hp.key for hp in v]
        duplicates = sorted({key for key in keys if keys.count(key) > 1})
        if duplicates:
            raise ValueError(f"test_hyperparameters overrides {duplicates} more than once")
        lists = [hp.key for hp in v if isinstance(hp.value, list)]
        if lists:
            raise ValueError(
                f"test_hyperparameters must be scalar (they are not expanded into variants), got a list for {lists}"
            )
        return v

    @field_validator("entry_point")
    @classmethod
    def validate_entry_point(cls, v: str | None) -> str | None:
        """An entry point must name both a module and an attribute."""
        if v is not None:
            module, _, attribute = v.partition(":")
            if not module or not attribute:
                raise ValueError(f"entry_point must be 'module.path:ClassName', got {v!r}")
        return v

    def get_hyperparameters_signature(self) -> str:
        """Hyperparameter signature, suffixed with the action discretization and the test overrides when present.

        The test overrides are part of the run directory, so two configurations that differ only in what they are
        tested on never share (and resume) the same run. Without overrides the signature is unchanged.
        """
        parts = [super().get_hyperparameters_signature()]
        if self.action_discretization is not None:
            parts.append(self.action_discretization.get_signature())
        if self.test_hyperparameters:
            overrides = BaseConfig(name=self.name, hyperparameters=self.test_hyperparameters)
            parts.append("tst_" + overrides.get_hyperparameters_signature())
        if len(parts) > 1 and parts[0] == "default":
            parts.pop(0)
        return "__".join(parts)

    def get_test_config(self) -> "EnvironmentConfig":
        """The configuration the test phase runs on: `hyperparameters` overridden by `test_hyperparameters`.

        Returns ``self`` when there is no override. The returned configuration keeps the entry point, python path and
        action discretization, and has no test overrides of its own.
        """
        if not self.test_hyperparameters:
            return self
        merged = self.get_hyperparameters_dict() | {hp.key: hp.value for hp in self.test_hyperparameters}
        return self.model_copy(
            update={
                "hyperparameters": [HyperParameter(key=key, value=value) for key, value in merged.items()],
                "test_hyperparameters": [],
            }
        )


class RunConfig(BaseModel):
    """Configuration for model evaluation after training."""

    num_episodes: int = Field(default=10, ge=1, description="Number of episodes to run during evaluation")
    render: bool = Field(default=False, description="Whether to render the environment during evaluation")


class HerculeConfig(BaseModel):
    """Main configuration class for Hercule framework."""

    name: str = Field(
        default="hercule_run",
        description="Configuration name for identifying the run and organizing output directories",
    )
    environments: list[str | EnvironmentConfig] = Field(
        default_factory=lambda: ["CartPole-v1"],
        description="List of Gymnasium environments to test (can be names or configurations)",
    )
    models: list[ModelConfig] = Field(
        default_factory=list, description="List of models to test with their configurations"
    )
    learn_max_epoch: int = Field(default=1000, ge=1, description="Maximum number of learning iterations")
    test_epoch: int = Field(default=100, ge=1, description="Number of testing iterations")
    base_output_dir: Path = Field(
        default_factory=lambda: Path("outputs"), description="Directory for saving results and models"
    )
    save_every_n_epoch: int = Field(default=500, ge=1, description="Number of epochs to save the model")
    evaluation: RunConfig | None = Field(default=None, description="Evaluation configuration after training")

    @field_validator("environments")
    @classmethod
    def validate_environments(cls, v: list[str | EnvironmentConfig]) -> list[str | EnvironmentConfig]:
        """Validate that environments list is not empty."""
        if not v:
            raise ValueError("At least one environment must be specified")
        return v

    @field_validator("base_output_dir", mode="before")
    @classmethod
    def validate_base_output_dir(cls, v: str | Path) -> Path:
        """Convert string to Path if needed."""
        return Path(v) if isinstance(v, str) else v

    def get_environment_configs(self) -> list[EnvironmentConfig]:
        """
        Get all environments as EnvironmentConfig objects.

        Returns:
            List of EnvironmentConfig objects (strings are converted to configs without hyperparameters)
        """
        configs = []
        for env in self.environments:
            if isinstance(env, str):
                configs.append(EnvironmentConfig(name=env))
            else:
                configs.append(env)
        return configs

    def get_environment_names(self) -> list[str]:
        """Get list of environment names."""
        return [env.name if isinstance(env, EnvironmentConfig) else env for env in self.environments]

    def get_model_names(self) -> list[str]:
        """Get list of model names."""
        return [model.name for model in self.models]

    def get_hyperparameters_for_model(self, model_name: str) -> dict[str, ParameterValue]:
        """Get hyperparameters for a specific model as a dictionary."""
        for model in self.models:
            if model.name == model_name:
                return model.get_hyperparameters_dict()
        return {}

    def get_hyperparameters_for_environment(self, env_name: str) -> dict[str, ParameterValue]:
        """Get hyperparameters for a specific environment as a dictionary."""
        for env in self.environments:
            if isinstance(env, EnvironmentConfig) and env.name == env_name:
                return env.get_hyperparameters_dict()
            elif isinstance(env, str) and env == env_name:
                return {}
        return {}

    def get_evaluation_config(self) -> dict[str, ParameterValue] | None:
        """Get evaluation configuration as a dictionary."""
        if self.evaluation is None:
            return None
        return {
            "num_episodes": self.evaluation.num_episodes,
            "render": self.evaluation.render,
        }

    def __str__(self) -> str:
        """Return a formatted string representation of the configuration."""
        config_dict = self.model_dump()

        # Convert Path objects to strings for JSON serialization
        def convert_paths(obj):
            if isinstance(obj, dict):
                return {k: convert_paths(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_paths(item) for item in obj]
            elif isinstance(obj, Path):
                return str(obj)
            else:
                return obj

        config_dict = convert_paths(config_dict)
        return json.dumps(config_dict, indent=2, ensure_ascii=False)

    def __repr__(self) -> str:
        """Return a detailed string representation of the configuration."""
        config_dict = self.model_dump()

        # Convert Path objects to strings and format for Python eval
        def convert_for_python(obj):
            if isinstance(obj, dict):
                return "{" + ", ".join(f'"{k}": {convert_for_python(v)}' for k, v in obj.items()) + "}"
            elif isinstance(obj, list):
                return "[" + ", ".join(convert_for_python(item) for item in obj) + "]"
            elif isinstance(obj, Path):
                return f'Path("{str(obj)}")'
            elif obj is None:
                return "None"
            elif isinstance(obj, bool):
                return str(obj)
            elif isinstance(obj, str):
                return f'"{obj}"'
            else:
                return str(obj)

        config_str = convert_for_python(config_dict)
        return f"HerculeConfig(**{config_str})"

    def expand_variants(self) -> "HerculeConfig":
        """
        Expand all configurations with list values into multiple variants.

        This method expands both models and environments that contain list values
        in their hyperparameters, generating all possible combinations using
        cartesian product.

        Returns:
            New HerculeConfig instance with all variants expanded.
        """
        # Expand all model configs
        expanded_models = []
        for model in self.models:
            expanded_models.extend(model.expand_variants())

        # Expand all environment configs
        expanded_environments = []
        for env in self.environments:
            if isinstance(env, str):
                # String environments are kept as-is
                expanded_environments.append(env)
            else:
                # EnvironmentConfig: expand variants
                expanded_environments.extend(env.expand_variants())

        # Create new config with expanded variants
        return HerculeConfig(
            name=self.name,
            environments=expanded_environments,
            models=expanded_models,
            learn_max_epoch=self.learn_max_epoch,
            test_epoch=self.test_epoch,
            base_output_dir=self.base_output_dir,
            save_every_n_epoch=self.save_every_n_epoch,
            evaluation=self.evaluation,
        )

    def get_directory_for(self, model: ModelConfig, environment: EnvironmentConfig) -> Path:
        """
        Get the directory for a specific model and environment.

        The directory path includes signatures of hyperparameters to ensure uniqueness:
        base_output_dir/name/environment_name[env_signature]/model_name[model_signature]
        """
        # Get hyperparameter signatures
        env_signature = environment.get_hyperparameters_signature()
        model_signature = model.get_hyperparameters_signature()

        return self.base_output_dir / self.name / environment.name / env_signature / model.name / model_signature

    def save(self) -> None:
        """
        Save configuration summary to config.yaml in the output directory.

        Creates the output directory if it doesn't exist.
        """
        output_path = self.base_output_dir / self.name
        output_path.mkdir(parents=True, exist_ok=True)

        config_summary_file = output_path / config_file_name
        with open(config_summary_file, "w", encoding="utf-8") as f:
            f.write(str(self))


def load_config_from_yaml(config_path: Path | str) -> HerculeConfig:
    """
    Load configuration from a YAML file.

    Args:
        config_path: Path to the YAML configuration file

    Returns:
        HerculeConfig: Loaded and validated configuration

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML parsing fails
        ValidationError: If configuration validation fails
    """
    config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with open(config_path, encoding="utf-8") as file:
        config_data = yaml.safe_load(file)

    config = HerculeConfig(**config_data)
    # A custom environment's python_path is relative to the YAML file, not to the current directory
    for environment in config.environments:
        if isinstance(environment, EnvironmentConfig):
            environment.python_path = [
                path if path.is_absolute() else (config_path.parent / path).resolve()
                for path in environment.python_path
            ]
    # Automatically expand variants with list values
    return config.expand_variants()


def create_default_config() -> HerculeConfig:
    """
    Create a default configuration.

    Returns:
        HerculeConfig: Default configuration instance
    """
    return HerculeConfig()
