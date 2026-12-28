import logging
from pathlib import Path
from typing import Final

from pydantic import BaseModel

from hercule.config import HerculeConfig, load_config_from_yaml
from hercule.environnements import EnvironmentFactory, save_environment
from hercule.models import create_model
from hercule.run import Runner


logger = logging.getLogger(__name__)

environment_file_name: Final = "environment.json"
test_environment_file_name: Final = "test_environment.json"


class Supervisor(BaseModel):
    config: HerculeConfig

    def __init__(self, config: HerculeConfig):
        super().__init__(config=config)

    @classmethod
    def create_from_path(cls, path: Path):
        """
        Crée une instance de Supervisor à partir d'un fichier de configuration YAML.
        """
        if not path.is_file():
            raise ValueError(f"Le chemin fourni n'est pas un fichier valide: {path}")

        if path.suffix.lower() not in [".yaml", ".yml"]:
            raise ValueError(f"Le fichier doit être un fichier YAML (.yaml ou .yml): {path}")

        config = load_config_from_yaml(path)
        return cls(config=config)

    def execute_learn_phase(self):
        environment_factory = EnvironmentFactory()
        for environment_config in self.config.get_environment_configs():
            for model_config in self.config.models:
                directory = self.config.get_directory_for(model_config, environment_config)
                logger.info(f"Running learn phase for {model_config.name} on {environment_config.name} in {directory}")

                # Create directory if it doesn't exist
                directory.mkdir(parents=True, exist_ok=True)

                environment = environment_factory.get_or_create_from_config(environment_config)

                # Save environment configuration for later use
                env_save_path = directory / environment_file_name
                save_environment(environment, env_save_path, environment_config)

                model = create_model(model_config.name)
                if not model.supports_environment(environment):
                    logger.warning(
                        f"Skipping {model_config.name} on {environment_config.name}: "
                        f"{model.describe_space_mismatch(environment)}"
                    )
                    continue

                provided_hyperparameters = model_config.get_hyperparameters_dict()
                model.configure(environment, provided_hyperparameters)
                model.load(directory)

                # Run training
                runner = Runner.load(directory)
                # Hyperparameters are automatically retrieved from the configured model
                runner.configure(model, environment)

                runner.learn(self.config.learn_max_epoch, self.config.save_every_n_epoch)

    def execute_test_phase(self):
        """Test every trained model, on the environment's `test_hyperparameters` overrides when it declares some.

        The run directory is the learning one (the overrides are part of its signature). With overrides, the
        environment actually tested on is saved as `test_environment.json` next to `environment.json`, which keeps
        describing the training environment (`hercule play` and reports rebuild that one).
        """
        environment_factory = EnvironmentFactory()
        for environment_config in self.config.get_environment_configs():
            test_config = environment_config.get_test_config()
            for model_config in self.config.models:
                directory = self.config.get_directory_for(model_config, environment_config)
                logger.info(f"Running test phase for {model_config.name} on {environment_config.name} in {directory}")

                environment = environment_factory.get_or_create_from_config(test_config)
                if test_config is not environment_config:
                    directory.mkdir(parents=True, exist_ok=True)
                    save_environment(environment, directory / test_environment_file_name, test_config)
                model = create_model(model_config.name)
                if not model.supports_environment(environment):
                    logger.warning(
                        f"Skipping {model_config.name} on {environment_config.name}: "
                        f"{model.describe_space_mismatch(environment)}"
                    )
                    continue

                provided_hyperparameters = model_config.get_hyperparameters_dict()
                model.configure(environment, provided_hyperparameters)
                model.load(directory)

                runner = Runner.load(directory)
                # Hyperparameters are automatically retrieved from the configured model
                runner.configure(model, environment)

                runner.test(self.config.test_epoch)
