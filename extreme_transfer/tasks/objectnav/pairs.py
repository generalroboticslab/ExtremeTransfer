"""Construct aligned abstract/realistic ObjectNav observation pairs."""

import csv
import gzip
import json
import re
import shutil
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from functools import lru_cache, partial
from multiprocessing import get_context
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import tyro
from PIL import Image
from tqdm import tqdm

from extreme_transfer.tasks.navigation import wall_visibility_mask_numba
from extreme_transfer.tasks.objectnav.wall_geometry import wall_free_map
from extreme_transfer.tasks.objectnav.env import (
    CONTOUR_COLOR,
    HFOV,
    GOAL_SYMBOLS,
    GOAL_TYPES,
    ICON_ROOT,
    MAP_COLOR,
    TRAVERSABLE_COLOR,
    UNOBSERVED_COLOR,
    SOURCE_GOAL_ALIASES,
    _draw_agent,
    _draw_symbol,
    _draw_visible_surfaces,
    _make_fov_mask,
)


CATEGORY_DATA = Path(__file__).resolve().parents[3] / "docs/hm3d_categories"
with (CATEGORY_DATA / "procthor_mapping_llm.tsv").open() as file:
    CATEGORY_SYMBOLS = {
        row["hm3d_category"]: (
            row["procthor_category"],
            float(row["cosine_similarity"]) if "cosine_similarity" in row else None,
        )
        for row in csv.DictReader(file, delimiter="\t")
    }
AVAILABLE_SYMBOLS = {path.stem for path in ICON_ROOT.glob("*.png")}
EXCLUDED_CATEGORIES = {
    "beam",
    "blinds",
    "ceiling",
    "column",
    "curtain",
    "door",
    "floor",
    "railing",
    "stairs",
    "wall",
    "window",
    "unknown",
    "unlabeled",
    "unlabelled",
}
# Exclude structural and unlabeled categories, including annotation aliases.
with (CATEGORY_DATA / "hm3dsem_category_mappings.tsv").open() as file:
    categories = list(csv.DictReader(file, delimiter="\t"))
    HM3D_CATEGORIES = {row["raw_category"]: row["mpcat40"] for row in categories}
    EXCLUDED_LABELS = {
        re.sub(r"[^a-z0-9]+", "_", row[field].lower()).strip("_")
        for row in categories
        if row["mpcat40"] in EXCLUDED_CATEGORIES
        for field in ("raw_category", "category")
    }


@dataclass
class Config:
    data_dir: Path = Path("data/objectnav")
    output_dir: Optional[Path] = None  # Use a new directory when rebuilding existing pairs.
    goal_annotations_dir: Path = CATEGORY_DATA.parents[1] / "data/objectnav/hm3d/v2/train/content"
    obs_size: int = 256
    view_distance: float = 5.0
    min_symbol_size: int = 15
    layout_only: bool = False
    exclude_non_goal: bool = False
    hfov: float = HFOV
    agent_radius: float = 0.18
    workers: int = 1
    visibility_height: float = 1.0  # Occlusion slice above the floor, independent of RGB camera height.
    visibility_mesh: Literal["semantic", "scene"] = "semantic"


def category_symbol(category):
    category = category.strip().lower()
    category_key = re.sub(r"[^a-z0-9]+", "_", category).strip("_")
    if (category_key in EXCLUDED_CATEGORIES or category_key in EXCLUDED_LABELS
            or any(word in ("unknown", "unlabeled", "unlabelled") for word in category_key.split("_"))):
        return None
    # The benchmark's semantic classes take precedence over visual proxies.
    if HM3D_CATEGORIES.get(category) in GOAL_SYMBOLS:
        return GOAL_SYMBOLS[HM3D_CATEGORIES[category]]
    # New exact/GPT mappings have no similarity score; retain the legacy TSV threshold.
    symbol, similarity = CATEGORY_SYMBOLS.get(category, (None, 0.0))
    if symbol in AVAILABLE_SYMBOLS and (similarity is None or similarity >= 0.85):
        return symbol
    return None


@lru_cache(maxsize=None)
def _scene_goal_symbols(scene_id, annotations_dir):
    scene = Path(scene_id).stem.removesuffix(".basis")
    path = Path(annotations_dir) / f"{scene}.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as file:
        dataset = json.load(file)
    symbols = {}
    for goals in dataset["goals_by_category"].values():
        for goal in goals:
            object_id = int(goal["object_id"])
            symbol = GOAL_SYMBOLS[goal["object_category"]]
            if object_id in symbols and symbols[object_id] != symbol:
                raise ValueError(f"Conflicting goal classes for object {object_id} in {path}")
            symbols[object_id] = symbol
    return symbols


def render_projected_observation(
    top_down_map,
    semantic_objects,
    agent_coord,
    agent_angle,
    meters_per_pixel,
    obs_size=256,
    view_distance=5.0,
    min_symbol_size=15,
    layout_only=False,
    hfov=HFOV,
    *,
    wall_free,
    agent_radius=0.18,
):
    """Render ObjectNav2D's agent view from one Habitat map/pose."""
    scene_image, free_space_image, pixels_per_meter, render_scale = _projected_scene(
        top_down_map,
        meters_per_pixel,
        obs_size,
        view_distance,
        wall_free=wall_free,
    )
    return _crop_projected_scene(
        scene_image,
        free_space_image,
        agent_coord,
        agent_angle,
        pixels_per_meter,
        render_scale,
        obs_size,
        view_distance,
        hfov,
        semantic_objects=() if layout_only else semantic_objects,
        min_symbol_size=min_symbol_size,
        agent_radius=agent_radius,
    )


def _projected_scene(
    top_down_map,
    meters_per_pixel,
    obs_size,
    view_distance,
    *,
    wall_free,
):
    if meters_per_pixel <= 0:
        raise ValueError("meters_per_pixel must be positive")

    traversable = np.asarray(top_down_map) == 1
    base_image = np.full((*traversable.shape, 3), MAP_COLOR, np.uint8)
    base_image[traversable] = TRAVERSABLE_COLOR
    contours, _ = cv2.findContours(
        traversable.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    pixels_per_meter = 1.0 / meters_per_pixel
    view_scale = obs_size / view_distance / pixels_per_meter
    render_scale = max(1, int(np.ceil(2 * view_scale)))
    scene_image = cv2.resize(
        base_image,
        (base_image.shape[1] * render_scale, base_image.shape[0] * render_scale),
        interpolation=cv2.INTER_NEAREST,
    )
    # Target a 0.75-pixel contour in the final observation.
    cv2.drawContours(
        scene_image,
        [contour * render_scale for contour in contours],
        -1, CONTOUR_COLOR,
        max(1, round(0.75 * render_scale / view_scale)), cv2.LINE_AA,
    )
    wall_free = (np.asarray(wall_free) != 0).astype(np.uint8)
    if wall_free.shape != traversable.shape:
        raise ValueError("wall_free must match the top-down map shape")
    free_space_image = cv2.resize(
        wall_free,
        (scene_image.shape[1], scene_image.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return scene_image, free_space_image, pixels_per_meter, render_scale


def _crop_projected_scene(
    scene_image,
    free_space_image,
    agent_coord,
    agent_angle,
    pixels_per_meter,
    render_scale,
    obs_size,
    view_distance,
    hfov=HFOV,
    *,
    semantic_objects=(),
    min_symbol_size=15,
    agent_radius=0.18,
):
    row, column = np.asarray(agent_coord, dtype=float)
    center = (column * render_scale, row * render_scale)
    crop_scale = obs_size / view_distance / pixels_per_meter / render_scale
    transform = cv2.getRotationMatrix2D(center, agent_angle + 90, crop_scale)
    transform[0, 2] += obs_size / 2 - center[0]
    transform[1, 2] += obs_size - center[1]
    image = cv2.warpAffine(
        scene_image,
        transform,
        (obs_size, obs_size),
        borderValue=MAP_COLOR,
    )

    _draw_agent(image, np.array([obs_size // 2, obs_size]), agent_radius * obs_size / view_distance)
    fov = _make_fov_mask(obs_size, hfov)
    # Cover a destination pixel before shrinking: point sampling can erase walls.
    footprint = int(np.ceil(1 / crop_scale)) | 1
    free_space = cv2.warpAffine(
        cv2.erode(free_space_image, np.ones((footprint, footprint), np.uint8)),
        transform,
        (obs_size, obs_size),
        flags=cv2.INTER_NEAREST,
        borderValue=255,
    )
    # Crop padding blocks rays but is not a physical surface.
    surfaces = cv2.compare(free_space, 0, cv2.CMP_EQ)
    free_space[free_space == 255] = 0
    mask = cv2.bitwise_and(fov, wall_visibility_mask_numba(free_space, fov))
    # Only first-hit mesh pixels qualify, not the FOV or cast-shadow edges.
    visible_surfaces = cv2.bitwise_and(mask, surfaces)
    image = cv2.bitwise_and(image, image, mask=mask)
    cv2.add(image, UNOBSERVED_COLOR, dst=image, mask=cv2.compare(mask, 0, cv2.CMP_EQ))
    _draw_visible_surfaces(image, visible_surfaces, mask)
    visible_objects = []
    for obj in semantic_objects:
        symbol = obj["symbol"] if "symbol" in obj else category_symbol(obj["category"])
        if symbol is None:
            continue
        position = transform @ np.r_[np.asarray(obj["map_coord"])[::-1] * render_scale, 1]
        size = np.asarray(obj["size"], dtype=float)[[0, 2]] * obs_size / view_distance
        rotation = float(obj.get("yaw", 0)) + agent_angle + 90
        corners = np.rint(cv2.boxPoints((tuple(position), tuple(size), -rotation))).astype(np.int32)
        if np.any(corners.max(axis=0) < 0) or np.any(corners.min(axis=0) >= obs_size):
            continue
        footprint = np.zeros_like(mask)
        cv2.fillConvexPoly(footprint, corners, 255)
        # Four pixels reject tiny raster leaks; bbox overlap can still
        # reveal a hidden surface. Use mesh surface visibility if needed.
        visible_footprint = cv2.bitwise_and(footprint, mask)
        if cv2.countNonZero(visible_footprint) < 4:
            continue
        # Keep the original mask immutable: reveals must never cascade.
        reveal = cv2.countNonZero(cv2.bitwise_and(footprint, visible_surfaces)) > 0
        object_mask = mask
        if reveal:
            # Allow visibility through this footprint, but retain shadows from
            # mesh outside it. One visible corner must not reveal the whole box.
            object_free = free_space.copy()
            object_free[footprint != 0] = 1
            object_mask = cv2.bitwise_and(fov, wall_visibility_mask_numba(object_free, fov))
        image[cv2.bitwise_and(footprint, object_mask) != 0] = MAP_COLOR
        visible_objects.append((symbol, position, size, rotation, object_mask))
    # Match the source renderer: all goal categories last, larger footprints first within each group.
    for symbol, position, size, rotation, object_mask in sorted(visible_objects, key=lambda item: (item[0] in GOAL_TYPES, -np.prod(item[2]))):
        overlay = image.copy()
        _draw_symbol(overlay, symbol, position, size,
                     min_symbol_size * obs_size / view_distance / pixels_per_meter,
                     rotation=rotation)
        cv2.copyTo(overlay, object_mask, image)
    image[fov == 0] = UNOBSERVED_COLOR
    return image


def _build_episode(config, output_dir, item):
    episode_path, frames = item
    episode = json.loads(episode_path.read_text(encoding="utf-8"))
    required = {"scene_id", "top_down_map", "meters_per_pixel", "floor_height", "map_bounds"}
    if not config.layout_only:
        required.update(("semantic_objects", "object_goal"))
    missing = required - episode.keys()
    if missing:
        raise ValueError(f"Missing geometry metadata {sorted(missing)} in {episode_path}; recollect with the updated collector")
    objects = () if config.layout_only else episode["semantic_objects"]
    if objects:
        symbols = _scene_goal_symbols(episode["scene_id"], config.goal_annotations_dir)
        for obj in objects:
            # Older recordings store Habitat's category_ID string, not semantic_id.
            object_id = int(obj["semantic_id"] if "semantic_id" in obj else obj["id"].rsplit("_", 1)[-1])
            symbol = symbols.get(object_id)
            if symbol is None:
                symbol = category_symbol(obj["category"])
                # Non-goal instances must not acquire a target icon through a visual proxy.
                if SOURCE_GOAL_ALIASES.get(symbol, symbol) in GOAL_TYPES:
                    symbol = "RoomDecor"
            obj["symbol"] = symbol
    if config.exclude_non_goal:
        objects = [obj for obj in objects if obj["symbol"] in GOAL_TYPES]
    with Image.open(episode_path.parent / episode["top_down_map"]) as image:
        top_down_map = np.asarray(image.convert("L"))
    scene_image, free_space_image, pixels_per_meter, render_scale = _projected_scene(
        top_down_map,
        float(episode["meters_per_pixel"]),
        config.obs_size,
        config.view_distance,
        wall_free=wall_free_map(
            episode["scene_id"],
            float(episode["floor_height"]) + config.visibility_height,
            tuple(tuple(bound) for bound in episode["map_bounds"]),
            top_down_map.shape,
            mesh=config.visibility_mesh,
        ),
    )
    source_dir = output_dir / "source"
    target_dir = output_dir / "target"
    records = []
    for step, rgb_path, metadata in frames:
        coord = np.asarray(metadata["coord"], dtype=float).reshape(-1, 2)[0]
        angle = (90 - np.rad2deg(float(np.asarray(metadata["angle"]).flat[0]))) % 360
        source = _crop_projected_scene(
            scene_image,
            free_space_image,
            coord,
            angle,
            pixels_per_meter,
            render_scale,
            config.obs_size,
            config.view_distance,
            config.hfov,
            semantic_objects=objects,
            min_symbol_size=config.min_symbol_size,
            agent_radius=config.agent_radius,
        )

        filename = f"{step:06d}.png"
        Image.fromarray(source).save(source_dir / filename)
        if config.layout_only:
            # Preserve the collected RGB exactly; only the source view changes.
            shutil.copyfile(rgb_path, target_dir / filename)
        else:
            with Image.open(rgb_path) as image:
                image.convert("RGB").save(target_dir / filename)
        records.append({
            "episode_id": metadata["episode_id"],
            "step": step,
            "source": f"source/{filename}",
            "target": f"target/{filename}",
            "metadata": {
                "scene_id": metadata["scene_id"],
                **({"object_goal": episode["object_goal"]} if "object_goal" in episode else {}),
                "map_coord": metadata["coord"][0],
                "heading": metadata["angle"][0],
            },
        })
    return records


def build_pairs(config: Config) -> int:
    if not 0 < config.hfov < 180:
        raise ValueError("hfov must be between 0 and 180 degrees")
    if config.workers < 1:
        raise ValueError("workers must be positive")
    raw_dir = config.data_dir / "raw3d"
    output_dir = config.output_dir or config.data_dir / ("pairs_layout" if config.layout_only else "pairs")
    source_dir = output_dir / "source"
    target_dir = output_dir / "target"
    source_dir.mkdir(parents=True, exist_ok=True)
    target_dir.mkdir(parents=True, exist_ok=True)

    rgb_files = sorted((raw_dir / "rgb").glob("*.png"))
    if not rgb_files:
        raise FileNotFoundError(f"No RGB frames found under {raw_dir / 'rgb'}")

    episodes = {}
    for step, rgb_path in enumerate(rgb_files):
        metadata_path = raw_dir / "metadata" / f"{rgb_path.stem}.json"
        if not metadata_path.exists():
            raise FileNotFoundError(f"Missing metadata for raw frame {rgb_path.stem}")
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if "episode_metadata" not in metadata:
            raise ValueError(f"Missing episode geometry reference in {metadata_path}; recollect with the updated collector")
        episode_path = raw_dir / metadata["episode_metadata"]
        episodes.setdefault(episode_path, []).append((step, rgb_path, metadata))

    build_episode = partial(_build_episode, config, output_dir)
    records = [None] * len(rgb_files)
    with (
        ProcessPoolExecutor(
            max_workers=min(config.workers, len(episodes)),
            mp_context=get_context("spawn"),
            initializer=cv2.setNumThreads,
            initargs=(1,),
        ) if config.workers > 1 else nullcontext()
    ) as pool, tqdm(total=len(rgb_files), desc="Building pairs") as progress:
        results = (
            pool.map(build_episode, episodes.items())
            if pool is not None else map(build_episode, episodes.items())
        )
        for episode_records in results:
            for record in episode_records:
                records[record["step"]] = record
            progress.update(len(episode_records))

    with (output_dir / "manifest.jsonl").open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record) + "\n")
    (output_dir / "config.json").write_text(json.dumps(
        dict(asdict(config), num_pairs=len(rgb_files)), default=str, indent=2,
    ) + "\n")
    return len(rgb_files)


def main(config: Config):
    count = build_pairs(config)
    output_dir = config.output_dir or config.data_dir / ("pairs_layout" if config.layout_only else "pairs")
    print(f"Created {count} pairs under {output_dir}")


if __name__ == "__main__":
    main(tyro.cli(Config))
