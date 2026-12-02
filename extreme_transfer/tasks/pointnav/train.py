"""Train PointNav on ProcTHOR layouts with Habitat VER."""

from dataclasses import dataclass

import tyro

from extreme_transfer.tasks.pointnav import PointNav2D
from extreme_transfer.training.ver import VERConfig, train


@dataclass
class Config(VERConfig):
    observation_size: int = 256


def main(config: Config):
    return train(config, "pointnav", PointNav2D, {"obs_size": config.observation_size})


if __name__ == "__main__":
    main(tyro.cli(Config))
