"""Train directly on HM3D with the source navigation VER settings."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
import tyro

from habitat.config.default_structured_configs import HabitatConfigPlugin, register_hydra_plugin
from habitat_baselines.config.default_structured_configs import HabitatBaselinesConfigPlugin

import extreme_transfer.integrations.run  # noqa: F401
from extreme_transfer.training.ver import VERConfig, train


@dataclass
class Config(VERConfig):
    task: Literal["pointnav", "objectnav"] = tyro.MISSING
    dataset_path: Optional[Path] = None
    scenes_dir: Optional[Path] = None
    env_seed: tyro.conf.Suppress[int] = 0
    capture_video: tyro.conf.Suppress[bool] = False
    cuda: tyro.conf.Suppress[bool] = True


def habitat_config(config: Config):
    register_hydra_plugin(HabitatConfigPlugin)
    register_hydra_plugin(HabitatBaselinesConfigPlugin)
    config_dir = Path(__file__).resolve().parents[2] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        native = compose(config_name=f"{config.task}/target")
    if config.dataset_path is not None:
        native.habitat.dataset.data_path = str(config.dataset_path)
    if config.scenes_dir is not None:
        native.habitat.dataset.scenes_dir = str(config.scenes_dir)
    OmegaConf.resolve(native)
    return native


def main(config: Config):
    train(config, config.task, habitat_config=habitat_config(config))


if __name__ == "__main__":
    main(tyro.cli(Config))
