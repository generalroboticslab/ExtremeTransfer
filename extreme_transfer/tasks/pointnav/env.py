"""Habitat-compatible PointNav over ProcTHOR floor plans."""

import cv2
import gym
from gym import spaces
import numpy as np

from extreme_transfer.tasks.navigation import relative_angle
from extreme_transfer.tasks.objectnav.env import ObjectNav2D, _make_fov_mask, _objects_in


class PointNav2D(ObjectNav2D):
    """PointNav with ObjectNav2D geometry and no semantic object symbols."""

    def __init__(
        self,
        *args,
        rotation_angle: float = 10.0,
        success_distance: float = 0.2,
        slack_reward: float = -0.01,
        agent_radius: float = 0.1,
        allow_sliding: bool = True,
        **kwargs,
    ):
        super().__init__(
            *args,
            rotation_angle=rotation_angle,
            success_distance=success_distance,
            slack_reward=slack_reward,
            agent_radius=agent_radius,
            allow_sliding=allow_sliding,
            **kwargs,
        )
        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(
                    0, 255, (self.obs_size, self.obs_size, 3), dtype=np.uint8
                ),
                "pointgoal_with_gps_compass": spaces.Box(
                    np.finfo(np.float32).min,
                    np.finfo(np.float32).max,
                    (2,),
                    dtype=np.float32,
                ),
            }
        )

    def reset(self, seed=None, options=None):
        gym.Env.reset(self, seed=seed)
        valid = np.empty((0, 2), dtype=int)
        for _ in range(100):
            house = self.houses[int(self.np_random.integers(len(self.houses)))]
            self._load_house(house, list(_objects_in(house["objects"])))
            traversable = np.argwhere(self.traversable_mask == 1)
            if not len(traversable):
                continue
            for _ in range(20):
                y, x = traversable[int(self.np_random.integers(len(traversable)))]
                self.goal_pos = np.array([x, y], dtype=np.float32)
                self.distance_map = self._distance_map([self.goal_pos])
                valid = np.argwhere(
                    np.isfinite(self.distance_map)
                    & (
                        self.distance_map
                        >= self.min_start_distance * self.pixels_per_meter
                    )
                )
                if len(valid):
                    break
            if len(valid):
                break
        else:
            raise RuntimeError("could not sample a reachable start/goal pair")

        y, x = valid[int(self.np_random.integers(len(valid)))]
        self.agent_pos = np.array([x, y], dtype=np.float32)
        self.agent_angle = float(self.np_random.uniform(0, 360))
        self.start_pos = self.agent_pos.copy()
        self.start_angle = self.agent_angle
        self.goal_type = "PointGoal"
        self.previous_distance = self._distance_to_goal()
        self.shortest_distance = self.previous_distance
        self.distance_travelled = 0.0
        self.trajectory = [self.agent_pos.copy()]
        return self._observation()

    def step(self, action):
        observation, reward, done, info = super().step(action)
        info["target"] = self.goal_pos.copy()
        return observation, reward, done, info

    def _draw_object(self, image, obj, position, map_scale=1.0, rotation_offset=0.0, wall_free=None):
        pass

    def _make_fov_mask(self):
        return _make_fov_mask(self.obs_size, hfov=90.0)

    def _observation(self):
        distance = (
            np.linalg.norm(self.goal_pos - self.agent_pos) / self.pixels_per_meter
        )
        angle = relative_angle(self.agent_pos, self.agent_angle, self.goal_pos)
        return {
            "rgb": self._agent_image(),
            "pointgoal_with_gps_compass": np.array(
                [distance, angle], dtype=np.float32
            ),
        }

    def _full_observation(self):
        image = super()._full_observation()
        cv2.circle(
            image,
            tuple(np.rint(self.goal_pos).astype(int)),
            5,
            (60, 170, 80),
            -1,
        )
        return image
