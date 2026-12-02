"""Low Fidelity ObjectNav Environment."""

import gzip
import json
from functools import lru_cache
from heapq import heappop, heappush
from pathlib import Path
from typing import Literal, Optional

import cv2
import gym
from gym import spaces
import numpy as np
from numba import njit
import prior
from procthor.databases import DEFAULT_PROCTHOR_DATABASE
from torch.utils.data.datapipes.map import SequenceWrapper

from extreme_transfer.tasks.navigation import dijkstra_multi_source_numba, dijkstra_numba, wall_visibility_mask_numba

GOAL_TYPES = ("Chair", "Bed", "HousePlant", "Toilet", "Television", "Sofa")
GOAL_SYMBOLS = dict(zip(("chair", "bed", "plant", "toilet", "tv_monitor", "sofa"), GOAL_TYPES))
SOURCE_GOAL_ALIASES = {"ArmChair": "Chair", "DogBed": "Bed"}
ACTIONS = ("Stop", "MoveForward", "TurnLeft", "TurnRight")
AGENT_COLOR = (128, 128, 128)
UNOBSERVED_COLOR = (76, 89, 107)
TRAVERSABLE_COLOR = (250, 249, 246)
MAP_COLOR = (201, 209, 219)
CONTOUR_COLOR = (104, 119, 135)
WALL_COLOR = (24, 71, 102) 
ICON_ROOT = Path(__file__).with_name("symbols")
DEFAULT_HOUSE_DIR = Path(__file__).resolve().parents[3] / "data/objectnav/procthor-100k/train"
# Habitat's 79-degree, 640x480 RGB becomes 341x256, then crops to 256x256.
HFOV = float(np.rad2deg(2 * np.arctan((256 / 341) * np.tan(np.deg2rad(79 / 2)))))


def _make_fov_mask(obs_size, hfov=HFOV):
    if not 0 < hfov < 180:
        raise ValueError("hfov must be between 0 and 180 degrees")
    mask = np.zeros((obs_size, obs_size), dtype=np.uint8)
    length = obs_size * 1.5
    apex = (obs_size // 2, obs_size)
    half_width = length * np.tan(np.deg2rad(hfov / 2))
    left = (int(apex[0] - half_width), int(apex[1] - length))
    right = (int(apex[0] + half_width), int(apex[1] - length))
    cv2.fillPoly(mask, [np.array([apex, left, right])], 255)
    return mask

@lru_cache(maxsize=None)
def _object_icon(kind):
    path = ICON_ROOT / f"{kind}.png"
    icon = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if icon is not None and icon.shape[-1] == 4:
        return cv2.cvtColor(icon, cv2.COLOR_BGRA2RGBA)
    return None


def _draw_symbol(image, kind, position, box_size, min_symbol_size, map_scale=1.0, rotation=0.0, wall_free=None, outline_width=1.0):
    """Draw a translucent symbol with an inset outline, in destination pixels."""
    icon = _object_icon(kind)

    box_width, box_height = np.maximum(np.asarray(box_size) * map_scale, 1)
    scale = max(
        min(box_width / icon.shape[1], box_height / icon.shape[0]),
        min_symbol_size * map_scale / min(icon.shape[:2]),
    )
    rotation %= 360
    if np.isclose(rotation, 0, atol=1e-3):
        width = max(1, round(icon.shape[1] * scale))
        height = max(1, round(icon.shape[0] * scale))
        transform = None
    else:
        transform = cv2.getRotationMatrix2D((icon.shape[1] / 2, icon.shape[0] / 2), rotation, scale)
        width = int(np.ceil(abs(transform[0, 0]) * icon.shape[1] + abs(transform[0, 1]) * icon.shape[0]))
        height = int(np.ceil(abs(transform[0, 1]) * icon.shape[1] + abs(transform[0, 0]) * icon.shape[0]))

    left = int(round(position[0] - width / 2))
    top = int(round(position[1] - height / 2))
    image_height, image_width = image.shape[:2]
    if left >= image_width or top >= image_height or left + width <= 0 or top + height <= 0:
        return
    if wall_free is not None:
        # Leave a source-map pixel of clearance for the final affine sampling.
        padding = max(1, round(map_scale))
        fits = (
            left >= padding and top >= padding
            and left + width + padding <= image_width
            and top + height + padding <= image_height
            and np.all(wall_free[top-padding:top+height+padding, left-padding:left+width+padding])
        )
        if not fits:
            x0, y0 = max(0, left-width-padding), max(0, top-height-padding)
            x1, y1 = min(image_width, left+2*width+padding), min(image_height, top+2*height+padding)
            room = wall_free[y0:y1, x0:x1].copy()
            open_pixels = np.argwhere(room)
            if len(open_pixels):
                center = np.asarray(position)[::-1] - (y0, x0)
                seed_y, seed_x = open_pixels[np.argmin(np.sum((open_pixels - center) ** 2, axis=1))]
                cv2.floodFill(room, None, (int(seed_x), int(seed_y)), 2)
                room = (room == 2).astype(np.uint8)
                valid = cv2.erode(
                    room, np.ones((height+2*padding, width+2*padding), np.uint8),
                    anchor=(padding, padding), borderType=cv2.BORDER_CONSTANT, borderValue=0,
                )
                origins = np.argwhere(valid)
                if len(origins):
                    origin = np.array([top-y0, left-x0])
                    new_y, new_x = origins[np.argmin(np.sum((origins - origin) ** 2, axis=1))]
                    left, top = int(new_x+x0), int(new_y+y0)

    right, bottom = left + width, top + height
    x0, y0 = max(0, left), max(0, top)
    x1, y1 = min(image_width, right), min(image_height, bottom)
    if x0 >= x1 or y0 >= y1:
        return

    if transform is None:
        interpolation = (cv2.INTER_AREA if width <= icon.shape[1] and height <= icon.shape[0] else cv2.INTER_LINEAR)
        icon = cv2.resize(icon, (width, height), interpolation=interpolation)
    else:
        transform[0, 2] += width / 2 - icon.shape[1] / 2
        transform[1, 2] += height / 2 - icon.shape[0] / 2
        icon = cv2.warpAffine(icon, transform, (width, height), flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))

    # Outline inside the silhouette, before clipping, so neither walls nor
    # viewport edges acquire a new halo. Keep cached icon assets untouched.
    radius = max(1, round(outline_width))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
    edge = cv2.subtract(icon[:, :, 3], cv2.erode(
        icon[:, :, 3], kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0,
    ))
    edge = edge[y0 - top : y1 - top, x0 - left : x1 - left, None].astype(np.float32) / 255
    icon = icon[y0 - top : y1 - top, x0 - left : x1 - left]
    alpha = icon[:, :, 3:4].astype(np.float32) * (0.8 / 255)
    patch = image[y0:y1, x0:x1]
    fill = icon[:, :, :3] * alpha + patch * (1 - alpha)
    patch[:] = (np.asarray(CONTOUR_COLOR) * edge + fill * (1 - edge)).astype(np.uint8)


def _draw_agent(image, center, radius):
    cv2.circle(image, tuple(np.rint(center).astype(int)), max(1, round(radius)), AGENT_COLOR, 1, cv2.LINE_AA,)


def _draw_visible_surfaces(image, surfaces, visibility):
    """Thicken visible surface hits one pixel into already visible space."""
    hits = cv2.bitwise_and(surfaces, visibility)
    edge = cv2.dilate(hits, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    image[(edge != 0) & (visibility != 0)] = WALL_COLOR


@njit
def _warp_visible_rgb_numba(rgb, inverse, mask):
    """Sample masked RGB with OpenCV's 10-bit coordinates and 5-bit fractions."""
    height, width = mask.shape
    image = np.zeros((height, width, 3), np.uint8)
    source_height, source_width = rgb.shape[:2]
    columns = np.arange(width)
    x_column = np.rint(inverse[0, 0] * columns * 1024).astype(np.int32)
    y_column = np.rint(inverse[1, 0] * columns * 1024).astype(np.int32)
    for y in range(height):
        x_row = int(np.rint((inverse[0, 1] * y + inverse[0, 2]) * 1024))
        y_row = int(np.rint((inverse[1, 1] * y + inverse[1, 2]) * 1024))
        for x in range(width):
            if not mask[y, x]:
                continue
            lx = (x_column[x] + x_row + 16) >> 5
            ly = (y_column[x] + y_row + 16) >> 5
            ix, iy = lx >> 5, ly >> 5
            fx, fy = lx & 31, ly & 31
            w00, w01 = (32 - fx) * (32 - fy), fx * (32 - fy)
            w10, w11 = (32 - fx) * fy, fx * fy
            if 0 <= ix < source_width - 1 and 0 <= iy < source_height - 1:
                for c in range(3):
                    value = (int(rgb[iy, ix, c]) * w00 + int(rgb[iy, ix + 1, c]) * w01
                             + int(rgb[iy + 1, ix, c]) * w10 + int(rgb[iy + 1, ix + 1, c]) * w11)
                    image[y, x, c] = (value + 512) >> 10
            else:
                for c in range(3):
                    a = int(rgb[iy, ix, c]) if 0 <= ix < source_width and 0 <= iy < source_height else MAP_COLOR[c]
                    b = int(rgb[iy, ix + 1, c]) if 0 <= ix + 1 < source_width and 0 <= iy < source_height else MAP_COLOR[c]
                    d = int(rgb[iy + 1, ix, c]) if 0 <= ix < source_width and 0 <= iy + 1 < source_height else MAP_COLOR[c]
                    e = int(rgb[iy + 1, ix + 1, c]) if 0 <= ix + 1 < source_width and 0 <= iy + 1 < source_height else MAP_COLOR[c]
                    image[y, x, c] = (a * w00 + b * w01 + d * w10 + e * w11 + 512) >> 10
    return image


def _read_house(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


@lru_cache(maxsize=2)
def _load_houses(house_dir=DEFAULT_HOUSE_DIR):
    print(f"Training on {house_dir}")
    if house_dir is None:
        return prior.load_dataset("procthor-10k", revision="ab3cacd0fc17754d4c080a3fd50b18395fae8647")["train"]
    directory = Path(house_dir).expanduser()
    files = sorted(path for path in directory.glob("*.json.gz") if path.name.removesuffix(".json.gz").isdecimal())
    if not files:
        raise FileNotFoundError(f"No house files in {directory}; generate the corpus or pass house_dir explicitly")
    return SequenceWrapper(files, deepcopy=False).map(_read_house)


def _objects_in(objects):
    """Yield each parent before its recursively nested children."""
    for obj in objects:
        yield obj
        yield from _objects_in(obj.get("children", ()))


def _object_type(obj):
    # Generated houses use numeric IDs; released 10k houses also include type prefixes.
    kind = DEFAULT_PROCTHOR_DATABASE.ASSET_ID_DATABASE.get(obj.get("assetId"), {}).get("objectType", obj["id"].split("|", 1)[0])
    # Rendering, goal selection and success regions share the canonical type.
    return SOURCE_GOAL_ALIASES.get(kind, kind)


class ObjectNav2D(gym.Env):
    metadata = {"render_modes": ["rgb_array", "agent", "full"], "render_fps": 10}

    def __init__(
        self,
        size: int = 500, # map size
        obs_size: int = 256, # observation size
        view_distance: float = 5.0, # corresponds to max_depth in Habitat
        step_size: float = 0.25, # move forward action distance
        rotation_angle: float = 30.0, # rotation action angle
        success_distance: float = 0.1, # geodesic tolerance to goal viewpoints
        success_reward: float = 2.5,
        slack_reward: float = -0.001,
        min_start_distance: float = 1.0,
        agent_radius: float = 0.18,
        allow_sliding: bool = False,
        mask_wall_occlusion: bool = True,
        obstacle_height: float = 0.3, # objects taller than this are obstacles
        min_symbol_size: int = 15, # ensure small objects are visible
        house_dir: Optional[Path] = DEFAULT_HOUSE_DIR,
        viewpoint_distance: float = 0.6, # agent-center distance to the object footprint
        ablation: Literal["full", "no-context", "random-context"] = "full",
    ):
        super().__init__()
        if ablation not in ("full", "no-context", "random-context"):
            raise ValueError(f"unsupported ablation {ablation!r}")
        self.houses = _load_houses(house_dir)
        assert len(self.houses) > 0, "houses must not be empty"
        assert obstacle_height >= 0, "obstacle_height must be non-negative"
        assert min_symbol_size >= 1, "min_symbol_size must be positive"
        assert view_distance > 0, "view_distance must be positive"
        if not np.isfinite(viewpoint_distance) or viewpoint_distance <= 0:
            raise ValueError("viewpoint_distance must be finite and positive")

        self.size = size
        self.obs_size = obs_size
        self.view_distance = view_distance
        self.step_size = step_size
        self.rotation_angle = rotation_angle
        self.success_distance = success_distance
        self.viewpoint_distance = viewpoint_distance
        self.success_reward = success_reward
        self.slack_reward = slack_reward
        self.min_start_distance = min_start_distance
        self.agent_radius = agent_radius
        self.allow_sliding = allow_sliding
        self.mask_wall_occlusion = mask_wall_occlusion
        self.obstacle_height = obstacle_height
        self.min_symbol_size = min_symbol_size
        self.ablation = ablation
        if ablation == "random-context":
            self._context_symbols = sorted(
                path.stem for path in ICON_ROOT.glob("*.png")
                if SOURCE_GOAL_ALIASES.get(path.stem, path.stem) not in GOAL_TYPES
            )
            if not self._context_symbols:
                raise FileNotFoundError(f"No non-goal symbols in {ICON_ROOT}")

        self.action_space = spaces.Discrete(len(ACTIONS))
        self.observation_space = spaces.Dict(
            {
                "rgb": spaces.Box(0, 255, (obs_size, obs_size, 3), dtype=np.uint8),
                "objectgoal": spaces.Box(0, len(GOAL_TYPES) - 1, (1,), dtype=np.int64),
                "compass": spaces.Box(-np.pi, np.pi, (1,), dtype=np.float32),
                "gps": spaces.Box(
                    np.finfo(np.float32).min,
                    np.finfo(np.float32).max,
                    (2,),
                    dtype=np.float32,
                ),
            }
        )
        self._fov_mask = self._make_fov_mask()
        self.agent_pos = None
        self.goal_bounds = []

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        for _ in range(100):
            house = self.houses[int(self.np_random.integers(len(self.houses)))]
            objects = list(_objects_in(house["objects"]))
            present = {_object_type(obj) for obj in objects}
            goals = [goal for goal in GOAL_TYPES if goal in present]
            if not goals:
                continue

            self._load_house(house, objects)
            self.goal_type = goals[int(self.np_random.integers(len(goals)))]
            goal_objects = [
                (obj, pos)
                for obj, pos in self.objects
                if _object_type(obj) == self.goal_type
            ]
            distance_map = self._object_distance_map(goal_objects)
            if distance_map is None:
                continue
            self.distance_map = distance_map

            valid = np.argwhere(
                np.isfinite(self.distance_map)
                & (self.distance_map >= self.min_start_distance * self.pixels_per_meter)
            )
            if len(valid):
                break
        else:
            raise RuntimeError("could not sample a reachable start/goal pair")

        y, x = valid[int(self.np_random.integers(len(valid)))]
        self.agent_pos = np.array([x, y], dtype=np.float32)
        self.agent_angle = float(self.np_random.uniform(0, 360))
        self.start_pos = self.agent_pos.copy()
        self.start_angle = self.agent_angle
        self.previous_distance = self._distance_to_goal()
        self.shortest_distance = self.previous_distance
        self.distance_travelled = 0.0
        self.trajectory = [self.agent_pos.copy()]
        return self._observation()

    def step(self, action):
        assert self.agent_pos is not None, "Cannot call env.step() before calling reset()"
        if not self.action_space.contains(action):
            raise ValueError(f"invalid action {action!r}")
        action = int(action)

        old_pos = self.agent_pos.copy()
        if action == 1:
            angle = np.deg2rad(self.agent_angle)
            delta = np.array([np.cos(angle), np.sin(angle)])
            candidate = self.agent_pos + delta * self.step_size * self.pixels_per_meter
            position = self._clip_move(self.agent_pos, candidate)
            if self.allow_sliding and not np.array_equal(position, candidate):
                slides = (
                    self.agent_pos + np.array([candidate[0] - self.agent_pos[0], 0]),
                    self.agent_pos + np.array([0, candidate[1] - self.agent_pos[1]]),
                )
                valid = [
                    position
                    for position in slides
                    if self._path_is_clear(self.agent_pos, position)
                ]
                if valid:
                    position = min(
                        valid, key=lambda position: np.linalg.norm(candidate - position)
                    )
            self.agent_pos = position
        elif action == 2:
            self.agent_angle = (self.agent_angle - self.rotation_angle) % 360
        elif action == 3:
            self.agent_angle = (self.agent_angle + self.rotation_angle) % 360

        if not np.array_equal(self.agent_pos, old_pos):
            self.trajectory.append(self.agent_pos.copy())

        distance = self._distance_to_goal()
        progress = self.previous_distance - distance
        if not np.isfinite(progress):
            progress = 0.0
        self.distance_travelled += (
            np.linalg.norm(self.agent_pos - old_pos) / self.pixels_per_meter
        )

        done = action == 0
        success = done and distance < self.success_distance
        reward = (progress + self.slack_reward + (self.success_reward if success else 0.0))
        self.previous_distance = distance

        spl = 1.0 if self.distance_travelled == 0 else self.shortest_distance / max(self.shortest_distance, self.distance_travelled)
        info = {
            "success": success,
            "spl_ratio": spl,
            "distance_to_goal": distance,
            "target": self.goal_type,
        }
        return self._observation(), float(reward), done, info

    def render(self, mode="rgb_array"):
        if mode in ("rgb_array", "agent"):
            return self._observation()["rgb"]
        if mode == "full":
            return self._full_observation()
        raise ValueError(f"unsupported render mode {mode!r}")

    def optimal_action(self):
        """Follow the distance gradient, planning discrete moves out of local minima."""
        if self._distance_to_goal() < self.success_distance:
            return 0

        step_pixels = self.step_size * self.pixels_per_meter
        while self._oracle_path and np.linalg.norm(self._oracle_path[0] - self.agent_pos) < 1e-5:
            self._oracle_path.pop(0)
        if self._oracle_path:
            direction = self._oracle_path[0] - self.agent_pos
            # Replan if another controller moved off the committed route.
            if not np.isclose(np.linalg.norm(direction), step_pixels, atol=1e-5) or not self._path_is_clear(self.agent_pos, self._oracle_path[0]):
                self._oracle_path.clear()

        if not self._oracle_path:
            lookahead = max(1, round(step_pixels))
            path = self._shortest_path(lookahead)
            waypoint = np.asarray(path[-1])
            direction = waypoint - self.agent_pos
            path_angle = np.rad2deg(np.arctan2(direction[1], direction[0])) % 360
            alternatives = []
            turn_count = round(360 / self.rotation_angle)
            for turns in range(turn_count):
                angle = (self.agent_angle + turns * self.rotation_angle) % 360
                radians = np.deg2rad(angle)
                candidate = self.agent_pos + step_pixels * np.array(
                    [np.cos(radians), np.sin(radians)]
                )
                if self._path_is_clear(self.agent_pos, candidate):
                    x, y = np.rint(candidate).astype(int)
                    path_error = abs((angle - path_angle + 180) % 360 - 180)
                    turn_cost = min(turns, turn_count - turns)
                    alternatives.append(
                        (self.distance_map[y, x], path_error, turn_cost, angle)
                    )
            if not alternatives:
                return 0
            best = min(alternatives)
            if best[0] >= self._distance_to_goal() * self.pixels_per_meter - 1e-6:
                self._oracle_path = self._oracle_escape_path()
                if not self._oracle_path:
                    return 0
            else:
                desired_angle = best[3]

        if self._oracle_path:
            direction = self._oracle_path[0] - self.agent_pos
            desired_angle = np.rad2deg(np.arctan2(direction[1], direction[0])) % 360
        angle_error = (desired_angle - self.agent_angle + 180) % 360 - 180
        if abs(angle_error) <= self.rotation_angle / 2:
            return 1
        return 3 if angle_error > 0 else 2

    def _oracle_escape_path(self):
        """Find a sequence of legal forward moves that improves goal distance."""
        step_pixels = self.step_size * self.pixels_per_meter
        start_distance = self._distance_to_goal() * self.pixels_per_meter
        angles = np.deg2rad(self.agent_angle + np.arange(round(360 / self.rotation_angle)) * self.rotation_angle)
        deltas = step_pixels * np.column_stack((np.cos(angles), np.sin(angles)))
        frontier = [(start_distance, 0, self.agent_pos.copy(), [])]
        seen = {tuple(np.round(self.agent_pos, 5))}

        for _ in range(2048):
            if not frontier:
                break
            _, _, position, path = heappop(frontier)
            for delta in deltas:
                candidate = position + delta
                key = tuple(np.round(candidate, 5))
                if key in seen or not self._path_is_clear(position, candidate):
                    continue
                seen.add(key)
                x, y = np.rint(candidate).astype(int)
                distance = self.distance_map[y, x]
                next_path = path + [candidate]
                if distance < start_distance - 1e-6:
                    return next_path
                heappush(frontier, (len(next_path) * step_pixels + distance, len(seen), candidate, next_path))
        return []

    def _load_house(self, house, objects):
        self._oracle_path = []
        floor_points = [
            point for room in house["rooms"] for point in room["floorPolygon"]
        ]
        world = np.array([[p["x"], p["z"]] for p in floor_points])
        low, high = world.min(axis=0), world.max(axis=0)
        extent = np.maximum(high - low, 1e-6)
        margin = 20
        self.pixels_per_meter = (self.size - 2 * margin) / extent.max()
        centered_margin = (self.size - extent * self.pixels_per_meter) / 2
        self._offset = centered_margin - low * self.pixels_per_meter

        self.traversable_mask = np.zeros((self.size, self.size), dtype=np.uint8)
        for room in house["rooms"]:
            polygon = self._project(room["floorPolygon"])
            cv2.fillPoly(self.traversable_mask, [polygon], 1)

        wall_width = self._wall_width = 3
        walls = {wall["id"]: wall for wall in house["walls"]}
        for wall_id, wall in walls.items():
            if "|exterior|" not in wall_id and not wall.get("empty", False):
                a, b = self._wall_endpoints(wall)
                cv2.line(self.traversable_mask, a, b, 0, wall_width)

        for door in house["doors"]:
            wall = walls.get(door["wall0"])
            if wall is not None:
                a, b = self._door_endpoints(wall, door)
                cv2.line(self.traversable_mask, a, b, 1, wall_width + 2)

        self.wall_free_mask = wall_free_mask = self.traversable_mask.copy()
        room_contours, _ = cv2.findContours(self.traversable_mask.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

        self.objects = [
            (obj, self._project_point(obj["position"]))
            for obj in objects
            if "position" in obj
        ]
        for obj, position in self.objects:
            dimensions = self._obstacle_dimensions(obj)
            if dimensions is not None:
                footprint_size = np.maximum(dimensions[[0, 2]] * self.pixels_per_meter, 1)
                cv2.fillConvexPoly(self.traversable_mask, np.rint(self._object_box(obj, position, footprint_size)).astype(np.int32), 0)

        scene_mask = self.traversable_mask.copy()
        radius = int(np.ceil(self.agent_radius * self.pixels_per_meter))
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1)
        )
        self.traversable_mask = cv2.erode(self.traversable_mask, kernel)

        self.base_image = np.full((self.size, self.size, 3), MAP_COLOR, np.uint8)
        self.base_image[scene_mask == 1] = TRAVERSABLE_COLOR

        # Render contours and symbols at twice their final pixel density before cropping.
        view_scale = self.obs_size / self.view_distance / self.pixels_per_meter
        self._render_scale = max(1, int(np.ceil(2 * view_scale)))
        render_size = self.size * self._render_scale
        self.scene_image = cv2.resize(
            self.base_image,
            (render_size, render_size),
            interpolation=cv2.INTER_NEAREST,
        )
        # Target a 0.75-pixel contour in the final observation.
        cv2.drawContours(
            self.scene_image,
            [contour * self._render_scale for contour in room_contours],
            -1, CONTOUR_COLOR,
            max(1, round(0.75 * self._render_scale / view_scale)), cv2.LINE_AA,
        )
        wall_free_image = cv2.resize(wall_free_mask, (render_size, render_size), interpolation=cv2.INTER_NEAREST)
        self.wall_free_image = wall_free_image if self.mask_wall_occlusion else None
        self._eroded_wall_free_image = None
        if self.mask_wall_occlusion:
            footprint = int(np.ceil(1 / (view_scale / self._render_scale))) | 1
            self._eroded_wall_free_image = cv2.erode(wall_free_image, np.ones((footprint, footprint), np.uint8))
        if self.ablation == "random-context":
            self._symbol_rng = np.random.Generator(self.np_random.bit_generator.jumped(1))
        # Draw all goal categories last; larger footprints first within each group.
        for obj, position in sorted(self.objects, key=lambda item: (_object_type(item[0]) in GOAL_TYPES, -np.prod(self._object_pixel_size(item[0])))):
            self._draw_object(self.scene_image, obj, position * self._render_scale, map_scale=self._render_scale, wall_free=wall_free_image)
        self.full_image = cv2.resize(self.scene_image, (self.size, self.size), interpolation=cv2.INTER_AREA)

    def _draw_object(self, image, obj, position, map_scale=1.0, rotation_offset=0.0, wall_free=None):
        kind = _object_type(obj)
        if kind not in GOAL_TYPES:
            if self.ablation == "no-context":
                return
            if self.ablation == "random-context":
                kind = self._symbol_rng.choice(self._context_symbols)
        yaw = (float(obj.get("rotation", {}).get("y", 0)) + rotation_offset) % 360
        _draw_symbol(image, kind, position, self._object_pixel_size(obj), self.min_symbol_size, map_scale, yaw, wall_free=wall_free,
                     outline_width=map_scale * self.view_distance * self.pixels_per_meter / self.obs_size)

    def _object_pixel_size(self, obj):
        size = self._object_dimensions(obj)
        if size is None:
            return np.full(2, self.min_symbol_size, dtype=np.float32)
        return np.maximum(size[[0, 2]] * self.pixels_per_meter, 1)

    def _obstacle_dimensions(self, obj):
        dimensions = self._object_dimensions(obj)
        if dimensions is not None and dimensions[1] > self.obstacle_height:
            return dimensions
        return None

    @staticmethod
    def _object_dimensions(obj):
        asset = DEFAULT_PROCTHOR_DATABASE.ASSET_ID_DATABASE.get(obj.get("assetId"))
        if asset is None:
            return None

        closed = asset["boundingBox"]
        size = np.array([closed["x"], closed["y"], closed["z"]], dtype=np.float32)
        opened = asset.get("states", {}).get("open", {}).get("boundingBox")
        if opened is not None:
            # Ceiling: interpolation only approximates partially opened geometry.
            openness = np.clip(float(obj.get("openness", 0)), 0, 1)
            open_size = np.array(
                [opened["x"], opened["y"], opened["z"]], dtype=np.float32
            )
            size += openness * (open_size - size)
        return size

    @staticmethod
    def _object_box(obj, position, size):
        yaw = float(obj.get("rotation", {}).get("y", 0))
        rectangle = (tuple(map(float, position)), tuple(map(float, size)), -yaw)
        return cv2.boxPoints(rectangle)

    def _project(self, points):
        world = np.array([[p["x"], p["z"]] for p in points])
        return np.rint(world * self.pixels_per_meter + self._offset).astype(np.int32)

    def _project_point(self, point):
        world = np.array([point["x"], point["z"]], dtype=np.float32)
        return world * self.pixels_per_meter + self._offset

    def _wall_endpoints(self, wall):
        points = wall["polygon"][:2]
        return tuple(self._project(points)[0]), tuple(self._project(points)[1])

    def _door_endpoints(self, wall, door):
        start = np.array([wall["polygon"][0][axis] for axis in ("x", "z")])
        end = np.array([wall["polygon"][1][axis] for axis in ("x", "z")])
        direction = (end - start) / np.linalg.norm(end - start)
        bounds = door["boundingBox"]
        points = [start + direction * bounds[bound]["x"] for bound in ("min", "max")]
        pixels = np.rint(
            np.asarray(points) * self.pixels_per_meter + self._offset
        ).astype(int)
        return tuple(pixels[0]), tuple(pixels[1])

    def _distance_map(self, positions):
        traversable = np.argwhere(self.traversable_mask == 1)
        sources = []
        for position in positions:
            x, y = np.rint(position).astype(int)
            outside = not (0 <= x < self.size and 0 <= y < self.size)
            if outside or not self.traversable_mask[y, x]:
                distances = (traversable[:, 1] - x) ** 2 + (traversable[:, 0] - y) ** 2
                y, x = traversable[int(np.argmin(distances))]
            sources.append((int(x), int(y)))
        return np.minimum.reduce(
            [dijkstra_numba(self.traversable_mask, source) for source in set(sources)]
        )

    def _object_distance_map(self, goal_objects):
        """Geodesic distance to navigable, wall-visible goal viewpoints."""
        sources = np.zeros_like(self.traversable_mask)
        self.goal_bounds = []
        margin = int(np.ceil(self.viewpoint_distance * self.pixels_per_meter)) + 1

        for obj, center in goal_objects:
            dimensions = self._object_dimensions(obj)
            footprint_size = np.zeros(2) if dimensions is None else dimensions[[0, 2]] * self.pixels_per_meter
            bounds = self._object_box(obj, center, footprint_size)
            self.goal_bounds.append((None if dimensions is None else bounds, center))
            x0, y0 = np.maximum(np.floor(bounds.min(axis=0)) - margin, 0).astype(int)
            x1, y1 = np.minimum(np.ceil(bounds.max(axis=0)) + margin + 1, self.size).astype(int)
            if x0 >= x1 or y0 >= y1:
                continue
            free_space = self.wall_free_mask[y0:y1, x0:x1]
            box_mask = np.zeros_like(free_space)
            cv2.fillConvexPoly(box_mask, np.rint(bounds - (x0, y0)).astype(np.int32), 1)
            if not np.any(box_mask):
                continue
            candidates = (
                cv2.distanceTransform(1 - box_mask, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
                <= self.viewpoint_distance * self.pixels_per_meter
            ) & (self.traversable_mask[y0:y1, x0:x1] == 1)
            if not np.any(candidates):
                continue

            targets = np.vstack((center, bounds, (bounds + np.roll(bounds, 1, axis=0)) / 2))
            targets = np.unique(np.rint(targets - (x0, y0)).astype(int), axis=0)
            visibility = np.zeros_like(free_space)
            view_mask = np.full_like(free_space, 255)
            for x, y in targets:
                visibility |= wall_visibility_mask_numba(free_space, view_mask, (x, y))
            if _object_type(obj) == "Television":
                # ProcTHOR wall TVs face their room along rotated local +Z.
                yaw = np.deg2rad(float(obj.get("rotation", {}).get("y", 0)))
                facing = np.array([np.sin(yaw), np.cos(yaw)])
                for target in targets:
                    for offset in range(1, self._wall_width + 2):
                        x, y = np.rint(target + offset * facing).astype(int)
                        if not (0 <= x < free_space.shape[1] and 0 <= y < free_space.shape[0]):
                            break
                        if free_space[y, x]:
                            visibility |= wall_visibility_mask_numba(free_space, view_mask, (x, y))
                            break
            sources[y0:y1, x0:x1] |= candidates & (visibility != 0)

        goals = np.argwhere(sources)[:, ::-1].copy()
        if not len(goals):
            return None
        return dijkstra_multi_source_numba(
            self.traversable_mask, goals, np.zeros(len(goals), dtype=np.float32)
        )

    def _distance_to_goal(self):
        x, y = np.rint(self.agent_pos).astype(int)
        return float(self.distance_map[y, x] / self.pixels_per_meter)

    def _shortest_path(self, max_steps):
        current = tuple(map(int, np.rint(self.agent_pos)))
        path = [current]
        neighbors = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))
        for _ in range(max_steps):
            x, y = current
            candidates = [
                (x + dx, y + dy)
                for dx, dy in neighbors
                if 0 <= x + dx < self.size and 0 <= y + dy < self.size
            ]
            next_point = min(candidates, key=lambda point: self.distance_map[point[1], point[0]])
            if (self.distance_map[next_point[1], next_point[0]]>= self.distance_map[y, x]):
                break
            path.append(next_point)
            current = next_point
        return path

    def _path_is_clear(self, start, end):
        return np.array_equal(self._clip_move(start, end), end)

    def _clip_move(self, start, end):
        """Traverse grid cells, stopping just before the first blocked boundary."""
        delta = end - start
        dx, dy = map(float, delta)
        x, y = np.floor(start + 0.5).astype(int)
        sx, sy = int(np.sign(dx)), int(np.sign(dy))
        tx = (x + sx * 0.5 - start[0]) / dx if dx else float("inf")
        ty = (y + sy * 0.5 - start[1]) / dy if dy else float("inf")
        stride_x = abs(1 / dx) if dx else float("inf")
        stride_y = abs(1 / dy) if dy else float("inf")
        fraction = 0.0
        while 0 <= x < self.size and 0 <= y < self.size and self.traversable_mask[y, x]:
            fraction = min(tx, ty)
            if fraction > 1:
                return end
            cross_x, cross_y = tx <= ty, ty <= tx
            # Do not pass diagonally between touching obstacle cells.
            if cross_x and cross_y and (
                not (0 <= x + sx < self.size and 0 <= y + sy < self.size)
                or not self.traversable_mask[y, x + sx]
                or not self.traversable_mask[y + sy, x]
            ):
                break
            if cross_x:
                x, tx = x + sx, tx + stride_x
            if cross_y:
                y, ty = y + sy, ty + stride_y
        # Keep the resulting center inside the free cell, including after rounding.
        return start + delta * max(0.0, fraction - 1e-4 / max(np.linalg.norm(delta), 1e-4))

    def _make_fov_mask(self):
        return _make_fov_mask(self.obs_size)

    def _full_observation(self):
        image = self.full_image.copy()
        points = np.rint(self.trajectory).astype(np.int32)
        if len(points) > 1:
            cv2.polylines(image, [points], False, (110, 110, 110), 2)

        _draw_agent(image, self.agent_pos, self.agent_radius * self.pixels_per_meter)
        cv2.putText(image, f"Goal: {self.goal_type}", (10, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        return image

    def _agent_image(self):
        center = tuple(
            (np.rint(self.agent_pos).astype(int) * self._render_scale).tolist()
        )
        view_scale = (
            self.obs_size
            / self.view_distance
            / self.pixels_per_meter
            / self._render_scale
        )
        transform = cv2.getRotationMatrix2D(center, self.agent_angle + 90, view_scale)
        transform[0, 2] += self.obs_size / 2 - center[0]
        transform[1, 2] += self.obs_size - center[1]
        mask = self._fov_mask
        if self.mask_wall_occlusion:
            free_space = cv2.warpAffine(
                self._eroded_wall_free_image,
                transform,
                (self.obs_size, self.obs_size),
                flags=cv2.INTER_NEAREST,
                borderValue=255,
            )
            # Crop padding blocks rays but is not a physical surface.
            surfaces = cv2.compare(free_space, 0, cv2.CMP_EQ)
            free_space[free_space == 255] = 0
            mask = cv2.bitwise_and(mask, wall_visibility_mask_numba(free_space, mask))

        image = _warp_visible_rgb_numba(self.scene_image, cv2.invertAffineTransform(transform), mask)
        _draw_agent(
            image,
            np.array([self.obs_size // 2, self.obs_size]),
            self.agent_radius * self.obs_size / self.view_distance,
        )
        if self.mask_wall_occlusion:
            _draw_visible_surfaces(image, surfaces, mask)
        image = cv2.bitwise_and(image, image, mask=mask)
        cv2.add(image, UNOBSERVED_COLOR, dst=image, mask=cv2.compare(mask, 0, cv2.CMP_EQ))
        return image

    def _observation(self):
        displacement = (self.agent_pos - self.start_pos) / self.pixels_per_meter
        angle = np.deg2rad(self.start_angle)
        forward = np.array([np.cos(angle), np.sin(angle)])
        right = np.array([-np.sin(angle), np.cos(angle)])
        heading = np.deg2rad(self.start_angle - self.agent_angle)
        heading = (heading + np.pi) % (2 * np.pi) - np.pi
        return {
            "rgb": self._agent_image(),
            "objectgoal": np.array([GOAL_TYPES.index(self.goal_type)], dtype=np.int64),
            "compass": np.array([heading], dtype=np.float32),
            "gps": np.array([displacement @ forward, displacement @ right], dtype=np.float32),
        }
