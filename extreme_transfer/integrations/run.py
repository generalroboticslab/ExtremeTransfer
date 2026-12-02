from dataclasses import dataclass, field
from pathlib import Path
from typing import List

import hydra
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf
from habitat.config.default import patch_config
from habitat.core.registry import registry
from habitat.datasets.object_nav.object_nav_dataset import ObjectNavDatasetV1
from habitat.sims.habitat_simulator.habitat_simulator import HabitatSim
from habitat_baselines.config.default_structured_configs import EvalConfig

import extreme_transfer.models.policy  # noqa: F401
import extreme_transfer.integrations.failure_modes  # noqa: F401
from extreme_transfer.integrations.top_down_map import (  # noqa: F401
    CustomTopDownMap,
)

from habitat_baselines.run import execute_exp


@registry.register_dataset(name="ObjectNavHM3DV1-v0")
class ObjectNavHM3DV1(ObjectNavDatasetV1):
    def __init__(self, config=None):
        super().__init__(config)
        if config is None:
            return
        scene_root = Path(config.scenes_dir)
        # Habitat joins the released episode IDs (hm3d/val/...) to scenes_dir.
        episode_root = scene_root / "hm3d"
        if episode_root.is_dir():  # Also accept Habitat's parent-directory layout.
            scene_root = episode_root
        scene_dataset = scene_root / "hm3d_annotated_basis.scene_dataset_config.json"
        if not scene_dataset.is_file():
            raise FileNotFoundError(f"Missing HM3D scene configuration for ObjectNav v1 episodes: {scene_dataset}")
        for episode in self.episodes:
            episode.scene_id = str(scene_root / Path(episode.scene_id).relative_to(episode_root))
            episode.scene_dataset_config = str(scene_dataset)


@registry.register_simulator(name="ObjectNavSim-v0")
class ObjectNavSim(HabitatSim):
    def create_sim_config(self, sensor_suite):
        config = super().create_sim_config(sensor_suite)
        if config.sim_cfg.navmesh_settings is None:
            raise ValueError("ObjectNavSim requires default_agent_navmesh=true")
        # HM3D-v2 challenge uses 5cm vertical cells; Habitat-Sim defaults to 20cm.
        config.sim_cfg.navmesh_settings.cell_height = 0.05
        return config


@dataclass
class CollectionEvalConfig(EvalConfig):
    collect_frames: int = 0
    collect_frames_dir: str = "collected_data"
    reset_on_collision: int = 0
    collect_workers: int = 1
    collect_gpus: List[int] = field(default_factory=list)


ConfigStore.instance().store(
    group="habitat_baselines/eval", name="collection", node=CollectionEvalConfig
)


@hydra.main(version_base=None, config_path="../../configs", config_name="pointnav/collect")
def main(config):
    # Habitat detaches sensor/measure configs, so resolve cross-config references first.
    OmegaConf.resolve(config)
    config = patch_config(config)
    evaluation = config.habitat_baselines.eval
    if evaluation.get("collect_workers", 1) != 1 or evaluation.get("collect_gpus"):
        from extreme_transfer.integrations.parallel_collection import collect_parallel

        collect_parallel(config)
    else:
        execute_exp(config, "eval" if config.habitat_baselines.evaluate else "train")


if __name__ == "__main__":
    main()
