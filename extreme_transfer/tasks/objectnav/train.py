"""Train ObjectNav2D with Habitat VER."""
from dataclasses import dataclass
from typing import Literal, Optional

import tyro
from extreme_transfer.tasks.objectnav.env import DEFAULT_HOUSE_DIR, ObjectNav2D
from extreme_transfer.training.ver import VERConfig, train


@dataclass
class Config(VERConfig):
    # Directory of generated houses; None selects the official ProcTHOR-10k train split.
    house_dir: Optional[str] = str(DEFAULT_HOUSE_DIR)
    # Render all symbols, only goal symbols, or random non-goal symbols fixed per episode.
    ablation: Literal["full", "no-context", "random-context"] = "full"


def main(config: Config):
    return train(config, "objectnav", ObjectNav2D,
                 {"house_dir": config.house_dir, "ablation": config.ablation})

if __name__ == "__main__":
    main(tyro.cli(Config))
