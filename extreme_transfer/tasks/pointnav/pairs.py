"""Construct aligned PointNav pairs with the shared ProcTHOR-style renderer."""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import tyro

from extreme_transfer.tasks.objectnav import pairs as objectnav_pairs


@dataclass
class Config:
    data_dir: Path = Path("data/pointnav")
    output_dir: Optional[Path] = None
    workers: int = 1


def build_pairs(data_dir: Path, output_dir: Optional[Path] = None, workers: int = 1) -> int:
    output_dir = output_dir or data_dir / "pairs"
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Use an empty output directory for PointNav pairs: {output_dir}")
    return objectnav_pairs.build_pairs(objectnav_pairs.Config(
        data_dir=data_dir,
        output_dir=output_dir,
        workers=workers,
        layout_only=True,
        obs_size=256,
        view_distance=5.0,
        hfov=90.0,
        agent_radius=0.1,
        visibility_height=1.0,
        visibility_mesh="scene",
    ))


def main(config: Config):
    count = build_pairs(config.data_dir, config.output_dir, config.workers)
    output_dir = config.output_dir or config.data_dir / "pairs"
    print(f"Created {count} pairs under {output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
