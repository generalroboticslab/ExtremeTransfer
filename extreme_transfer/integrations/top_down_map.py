import numpy as np

from habitat.core.registry import registry
from habitat.core.simulator import AgentState
from habitat.tasks.nav.nav import TopDownMap as _TopDownMap
from habitat.utils.visualizations import maps


@registry.register_measure(name="CustomTopDownMap")
class CustomTopDownMap(_TopDownMap):
    """Modified from Habitat's TopDownMap to not render agent trajectory."""

    def reset_metric(self, episode, *args, **kwargs):
        self._static_metadata = None
        self._emit_static_metadata = False
        super().reset_metric(episode, *args, **kwargs)
        self._static_metadata = self._map_metadata()
        if getattr(episode, "object_category", None) is not None:
            self._static_metadata.update(self._project_semantic_objects(episode))
        self._emit_static_metadata = True
        self._metric.update(self._static_metadata)

    def update_metric(self, episode, action, *args, **kwargs):
        super().update_metric(episode, action, *args, **kwargs)
        if self._emit_static_metadata:
            self._metric.update(self._static_metadata)
            self._emit_static_metadata = False

    def update_map(self, agent_state: AgentState, agent_index: int):
        agent_position = agent_state.position
        a_x, a_y = maps.to_grid(
            agent_position[2],
            agent_position[0],
            (self._top_down_map.shape[0], self._top_down_map.shape[1]),
            sim=self._sim,
        )

        angle = _TopDownMap.get_polar_angle(agent_state)
        self.update_fog_of_war_mask(np.array([a_x, a_y]), angle)

        self._previous_xy_location[agent_index] = (a_y, a_x)
        return a_x, a_y

    def _project_semantic_objects(self, episode):
        shape = self._top_down_map.shape
        agent_state = self._sim.get_agent_state()
        floor_height = float(agent_state.position[1])
        objects = []
        for obj in self._sim.semantic_annotations().objects:
            if obj is None or obj.category is None:
                continue

            try:
                obb = obj.obb
                center = np.asarray(obb.center, dtype=float)
                size = np.asarray(obb.sizes, dtype=float)
                rotation = np.asarray(obb.rotation, dtype=float)
                category = obj.category.name()
            except (AttributeError, TypeError, ValueError):
                continue
            if (
                len(center) != 3
                or len(size) != 3
                or len(rotation) != 4
                or not np.all(np.isfinite(center))
                or not np.all(np.isfinite(size))
                or not np.all(np.isfinite(rotation))
                or not self._is_on_same_floor(center[1], floor_height)
            ):
                continue

            row, column = maps.to_grid(
                center[2], center[0], shape, sim=self._sim
            )
            if not (0 <= row < shape[0] and 0 <= column < shape[1]):
                continue

            # Habitat-Sim exposes the OBB quaternion as [x, y, z, w].
            x, y, z, w = rotation
            yaw = np.degrees(
                np.arctan2(2 * (w * y + x * z), 1 - 2 * (y * y + z * z))
            )
            objects.append(
                {
                    "id": str(obj.id),
                    "semantic_id": int(obj.semantic_id),
                    "category": str(category),
                    "map_coord": [int(row), int(column)],
                    "size": size.tolist(),
                    "yaw": float(yaw),
                }
            )

        if not objects:
            raise RuntimeError(
                f"No same-floor semantic objects found for ObjectNav episode "
                f"{episode.episode_id}; check that HM3D semantic annotations "
                "are installed"
            )

        return {
            "semantic_objects": objects,
            "object_goal": episode.object_category,
        }

    def _map_metadata(self):
        agent_state = self._sim.get_agent_state()
        floor_height = float(agent_state.position[1])
        lower, upper = self._sim.pathfinder.get_bounds()
        return {
            "floor_height": floor_height,
            "camera_height": float(agent_state.sensor_states["rgb"].position[1]) - floor_height,
            "map_bounds": [
                np.asarray(lower, dtype=float).tolist(),
                np.asarray(upper, dtype=float).tolist(),
            ],
            "meters_per_pixel": float(
                maps.calculate_meters_per_pixel(
                    self._map_resolution, sim=self._sim
                )
            ),
        }
