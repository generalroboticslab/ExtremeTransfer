"""ObjectNav failure rates, aggregated by Habitat's existing evaluation logger.

Uses RTNav's outcome taxonomy (heuristics, not proof of a perception error):
https://github.com/generalroboticslab/RTNav/blob/main/envs/ovon/ovon/measurements/nav.py
Rates use all evaluated episodes as the denominator; successful episodes have
zero in all five bins. Existing logs contain ``failure_modes.<name>``:
stop_too_far (STOP after seeing the goal), misidentification (STOP without
seeing it), exploration (no STOP and never seen), recognition_failure (seen
but never reached), and stop_failure (reached but no STOP). These are evaluated
at episode end, with Habitat's own success distance and a 1% visible-area cutoff.
Run this module directly for a simulator-free self-check.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from habitat.config.default_structured_configs import HabitatSimSemanticSensorConfig, MeasurementConfig
from habitat.core.embodied_task import Measure
from habitat.core.registry import registry
from habitat.tasks.nav.nav import DistanceToGoal, Success
from hydra.core.config_store import ConfigStore
from omegaconf import OmegaConf


@dataclass
class FailureModesConfig(MeasurementConfig):
    type: str = "FailureModes"
    goal_seen_threshold: float = 0.01
    success_distance: float = "${habitat.task.measurements.success.success_distance}"
    resize_size: int = "${habitat_baselines.rl.policy.main_agent.obs_transforms.resize_shortest_edge.size}"
    crop_height: int = "${habitat_baselines.rl.policy.main_agent.obs_transforms.center_cropper.height}"
    crop_width: int = "${habitat_baselines.rl.policy.main_agent.obs_transforms.center_cropper.width}"


def failure_mode(success, stopped, seen, reached):
    if success:
        return "success"
    if stopped:
        return "stop_too_far" if seen else "misidentification"
    if not seen:
        return "exploration"
    return "stop_failure" if reached else "recognition_failure"


@registry.register_measure
class FailureModes(Measure):
    cls_uuid = "failure_modes"
    modes = ("stop_too_far", "stop_failure", "recognition_failure", "misidentification", "exploration")

    def __init__(self, sim, config, **kwargs):
        super().__init__()
        if not 0 < config.goal_seen_threshold <= 1:
            raise ValueError("goal_seen_threshold must be in (0, 1]")
        self._sim, self._config = sim, config

    def _get_uuid(self, **kwargs):
        return self.cls_uuid

    def reset_metric(self, episode, task, observations, **kwargs):
        task.measurements.check_measure_dependencies(self.uuid, [DistanceToGoal.cls_uuid, Success.cls_uuid])
        # Official HM3D-v2 goal object_id is the semantic annotation ID, not
        # the index into semantic_scene.objects (that list can contain holes).
        self._goal_ids = np.array([int(goal.object_id) for goal in episode.goals])
        ids = {obj.semantic_id for obj in self._sim.semantic_annotations().objects if obj is not None}
        if not len(self._goal_ids) or not set(self._goal_ids).issubset(ids):
            raise ValueError(f"Goal IDs do not match the semantic scene: {episode.scene_id}")
        self._goal_seen = self._reached = False
        self._max_area = 0.0
        self._steps = 0
        self.update_metric(episode=episode, task=task, observations=observations)

    def update_metric(self, episode, task, observations, action=None, **kwargs):
        # Match the policy's resize and center crop: objects outside its RGB
        # crop must not count as seen. Semantic observations never enter policy inputs.
        semantic = observations["semantic"]
        h, w = semantic.shape[:2]
        scale = self._config.resize_size / min(h, w)
        semantic = cv2.resize(semantic, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_NEAREST)
        h, w = self._config.crop_height, self._config.crop_width
        if not (0 < h <= semantic.shape[0] and 0 < w <= semantic.shape[1]):
            raise ValueError("Failure analysis requires a valid RGB center crop")
        y, x = semantic.shape[0] // 2 - h // 2, semantic.shape[1] // 2 - w // 2
        area = float(np.isin(semantic[y:y+h, x:x+w], self._goal_ids).mean())
        # Coverage measures exposure, not recognition; diagnosing
        # perception itself would require policy-side detection evidence.
        self._max_area = max(self._max_area, area)
        self._goal_seen |= area >= self._config.goal_seen_threshold
        distance = task.measurements.measures[DistanceToGoal.cls_uuid].get_metric()
        self._reached |= distance < self._config.success_distance
        self._steps += int(action is not None)
        metrics = {"goal": episode.object_category, **dict.fromkeys(self.modes, 0.0)}
        mode = failure_mode(task.measurements.measures[Success.cls_uuid].get_metric(),
                            task.is_stop_called, self._goal_seen, self._reached)
        if mode != "success":
            metrics[mode] = 1.0
        metrics.update(goal_seen=float(self._goal_seen), reached_goal=float(self._reached),
                       area_seen=self._max_area, num_steps=self._steps)
        self._metric = metrics


cs = ConfigStore.instance()
cs.store(group="habitat/task/measurements", name="failure_modes", node=FailureModesConfig)
semantic_config = OmegaConf.structured(HabitatSimSemanticSensorConfig)
for key in ("height", "width", "hfov", "position", "orientation"):
    semantic_config[key] = "${habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor." + key + "}"
cs.store(group="habitat/simulator/sim_sensors", name="failure_analysis_semantic", node=semantic_config)


if __name__ == "__main__":
    from types import SimpleNamespace as NS

    distance, success = NS(value=1.0), NS(value=0.0)
    distance.get_metric = lambda: distance.value
    success.get_metric = lambda: success.value
    task = NS(is_stop_called=False, measurements=NS(
        measures={"distance_to_goal": distance, "success": success},
        check_measure_dependencies=lambda *args: None))
    sim = NS(semantic_annotations=lambda: NS(objects=[None, NS(semantic_id=7)]))
    episode = NS(goals=[NS(object_id=7)], scene_id="test", object_category="chair")
    config = NS(goal_seen_threshold=0.01, success_distance=0.1, resize_size=10, crop_height=10, crop_width=10)
    measure = FailureModes(sim, config)
    pixels = np.zeros((10, 20), dtype=np.int32)
    pixels[:, :4] = 7  # Goal outside the policy crop must not count.
    observation = {"semantic": pixels[..., None]}  # Habitat returns H x W x 1.
    measure.reset_metric(episode, task, observation)
    assert measure.get_metric()["exploration"] == 1 and measure.get_metric()["num_steps"] == 0
    task.is_stop_called = True
    measure.update_metric(episode, task, observation, action={"action": 0})
    assert measure.get_metric()["misidentification"] == 1
    pixels[0, 5] = 7  # Exactly 1% of the crop.
    measure.update_metric(episode, task, observation)
    assert measure.get_metric()["stop_too_far"] == 1
    task.is_stop_called = False
    measure.update_metric(episode, task, observation)
    assert measure.get_metric()["recognition_failure"] == 1
    distance.value = 0.1  # Same strict threshold as Habitat Success.
    measure.update_metric(episode, task, observation)
    assert measure.get_metric()["recognition_failure"] == 1
    distance.value = 0.09
    measure.update_metric(episode, task, observation)
    assert measure.get_metric()["stop_failure"] == 1
    pixels[:] = 0
    distance.value = 2.0
    measure.update_metric(episode, task, observation)
    assert measure.get_metric()["stop_failure"] == 1  # Remember the earlier opportunity.
    success.value = 1.0
    measure.update_metric(episode, task, observation)
    assert sum(measure.get_metric()[key] for key in measure.modes) == 0
    success.value = 0.0
    measure.reset_metric(episode, task, observation)
    assert measure.get_metric()["goal_seen"] == measure.get_metric()["reached_goal"] == 0
    assert measure.get_metric()["num_steps"] == 0
    print("Failure modes, crop, thresholds, episode history and reset checks passed")

    # Exercise the entry point and Habitat's detached metric/sensor configs.
    from pathlib import Path
    from unittest.mock import patch
    from habitat.utils.visualizations.utils import overlay_frame
    from habitat_baselines.utils.info_dict import extract_scalars_from_info
    from hydra import compose, initialize_config_dir
    from extreme_transfer.integrations import run

    info = {"failure_modes": measure.get_metric()}
    with patch("habitat.utils.visualizations.utils.overlay_text_to_image") as draw_text:
        overlay_frame(np.zeros((256, 256, 3), dtype=np.uint8), info)
    assert "failure_modes.goal: chair" in draw_text.call_args.args[1]
    assert "failure_modes.goal" not in extract_scalars_from_info(info)

    with initialize_config_dir(version_base=None, config_dir=str(Path(__file__).resolve().parents[2] / "configs")):
        config = compose(config_name="objectnav/target", overrides=[
            "habitat_baselines.evaluate=true",
            "habitat_baselines.rl.policy.main_agent.obs_transforms.resize_shortest_edge.size=32",
            "habitat_baselines.rl.policy.main_agent.obs_transforms.center_cropper.height=24",
            "habitat_baselines.rl.policy.main_agent.obs_transforms.center_cropper.width=28",
            "habitat.task.measurements.success.success_distance=0.2",
            "habitat.simulator.agents.main_agent.sim_sensors.rgb_sensor.width=800",
        ])
    with patch.object(run, "execute_exp") as execute:
        run.main.__wrapped__(config)
    worker_config, mode = execute.call_args.args
    assert mode == "eval"
    detached = OmegaConf.create(worker_config.habitat.task.measurements.failure_modes)
    assert (detached.resize_size, detached.crop_height, detached.crop_width, detached.success_distance) == (32, 24, 28, 0.2)
    FailureModes(sim, detached).reset_metric(episode, task, observation)
    sensor = OmegaConf.create(worker_config.habitat.simulator.agents.main_agent.sim_sensors.semantic_sensor)
    assert (sensor.width, sensor.height, sensor.hfov) == (800, 480, 79)
    assert list(sensor.position) == [0.0, 0.88, 0.0] and list(sensor.orientation) == [0.0, 0.0, 0.0]
    print("Detached worker configs preserve overridden crop, success distance and camera settings")
