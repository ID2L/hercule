"""Tests for `EnvironmentConfig.test_hyperparameters`: evaluating on another configuration than the one trained on.

Roadmap H1 ("learn on n circuits, test on p unseen ones"). The overrides apply to the test phase only, are part of
the run directory's signature, and the environment actually tested on is saved as `test_environment.json`.
"""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from hercule.config import EnvironmentConfig, HerculeConfig, HyperParameter, ModelConfig, load_config_from_yaml
from hercule.reports.run_table import build_run_table, format_environment_summary
from hercule.supervisor import Supervisor, environment_file_name, test_environment_file_name


def _env(**overrides) -> EnvironmentConfig:
    return EnvironmentConfig(
        name="CartPole-v1",
        hyperparameters=[HyperParameter(key="max_episode_steps", value=200)],
        test_hyperparameters=[HyperParameter(key=key, value=value) for key, value in overrides.items()],
    )


@pytest.mark.unit
def test_signature_is_unchanged_without_overrides() -> None:
    assert _env().get_hyperparameters_signature() == "max_epi_ste_200"


@pytest.mark.unit
def test_overrides_are_part_of_the_signature() -> None:
    assert _env(max_episode_steps=5).get_hyperparameters_signature() == "max_epi_ste_200__tst_max_epi_ste_5"
    bare = EnvironmentConfig(name="CartPole-v1", test_hyperparameters=[HyperParameter(key="sutton", value=True)])
    assert bare.get_hyperparameters_signature() == "tst_sut_True"


@pytest.mark.unit
def test_test_config_merges_overrides_key_by_key() -> None:
    config = EnvironmentConfig(
        name="CartPole-v1",
        entry_point="some.module:Env",
        hyperparameters=[HyperParameter(key="a", value=1), HyperParameter(key="b", value=2)],
        test_hyperparameters=[HyperParameter(key="b", value=3), HyperParameter(key="c", value=4)],
    )
    test_config = config.get_test_config()
    assert test_config.get_hyperparameters_dict() == {"a": 1, "b": 3, "c": 4}
    assert test_config.entry_point == "some.module:Env"
    assert test_config.test_hyperparameters == []
    plain = _env()
    assert plain.get_test_config() is plain


@pytest.mark.unit
@pytest.mark.parametrize(
    "overrides",
    [
        [HyperParameter(key="a", value=[1, 2])],
        [HyperParameter(key="a", value=1), HyperParameter(key="a", value=2)],
    ],
)
def test_lists_and_duplicate_keys_are_refused(overrides) -> None:
    with pytest.raises(ValidationError):
        EnvironmentConfig(name="CartPole-v1", test_hyperparameters=overrides)


@pytest.mark.unit
def test_overrides_survive_variant_expansion(tmp_path: Path) -> None:
    config_file = tmp_path / "c.yaml"
    config_file.write_text(
        """
name: "h1"
environments:
  - name: "CartPole-v1"
    hyperparameters:
      - key: "max_episode_steps"
        value: [100, 200]
    test_hyperparameters:
      - key: "max_episode_steps"
        value: 5
models:
  - name: "dummy"
""",
        encoding="utf-8",
    )
    config = load_config_from_yaml(config_file)
    signatures = sorted(env.get_hyperparameters_signature() for env in config.get_environment_configs())
    assert signatures == ["max_epi_ste_100__tst_max_epi_ste_5", "max_epi_ste_200__tst_max_epi_ste_5"]


@pytest.mark.unit
def test_test_phase_runs_on_the_overridden_environment(temp_test_dir: Path) -> None:
    """Learning episodes may last up to 200 steps; test episodes are capped at the overridden 5."""
    environment = _env(max_episode_steps=5)
    model = ModelConfig(name="dummy", hyperparameters=[HyperParameter(key="seed", value=0)])
    config = HerculeConfig(
        name="h1",
        environments=[environment],
        models=[model],
        learn_max_epoch=20,
        test_epoch=5,
        save_every_n_epoch=20,
        base_output_dir=temp_test_dir,
    )
    supervisor = Supervisor(config=config)
    supervisor.execute_learn_phase()
    supervisor.execute_test_phase()

    directory = config.get_directory_for(model, environment)
    run_info = json.loads((directory / "run_info.json").read_text(encoding="utf-8"))
    learning_steps = [m["steps_number"] for m in run_info["learning_metrics"]]
    testing_steps = [m["steps_number"] for m in run_info["testing_metrics"]]
    assert len(testing_steps) == 5 and max(testing_steps) <= 5
    assert max(learning_steps) > 5  # a random CartPole episode lasts ~20 steps

    trained_on = json.loads((directory / environment_file_name).read_text(encoding="utf-8"))
    tested_on = json.loads((directory / test_environment_file_name).read_text(encoding="utf-8"))
    assert trained_on["max_episode_steps"] == 200 and tested_on["max_episode_steps"] == 5

    record = build_run_table(directory).records[0]
    assert record.test_max_episode_steps == 5
    summary = format_environment_summary(
        record.env_id,
        record.env_kwargs,
        record.max_episode_steps,
        record.test_env_kwargs,
        record.test_max_episode_steps,
    )
    assert "different configuration: max episode steps: 5" in summary


@pytest.mark.unit
def test_no_test_environment_file_without_overrides(temp_test_dir: Path) -> None:
    environment = _env()
    model = ModelConfig(name="dummy")
    config = HerculeConfig(
        name="h1",
        environments=[environment],
        models=[model],
        learn_max_epoch=2,
        test_epoch=1,
        save_every_n_epoch=2,
        base_output_dir=temp_test_dir,
    )
    supervisor = Supervisor(config=config)
    supervisor.execute_learn_phase()
    supervisor.execute_test_phase()
    directory = config.get_directory_for(model, environment)
    assert not (directory / test_environment_file_name).exists()
    assert build_run_table(directory).records[0].test_env_kwargs is None
