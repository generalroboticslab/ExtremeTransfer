"""All HM3D mesh surfaces sliced at the configured height for visibility."""

from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@lru_cache(maxsize=1)
def _scene_triangles(scene_id, mesh="semantic"):
    # Magnum ships with Habitat-Sim. Semantic colors do not affect visibility.
    from magnum import MeshPrimitive, scenetools, trade

    if mesh == "semantic":
        path = Path(scene_id).with_suffix("").with_suffix(".semantic.glb")
    elif mesh == "scene":
        path = Path(scene_id)
    else:
        raise ValueError(f"Unsupported visibility mesh {mesh!r}")
    if not path.is_file():
        raise FileNotFoundError(f"Wall visibility requires the HM3D {mesh} mesh: {path}")
    manager = trade.ImporterManager()
    importer = manager.load_and_instantiate("GltfImporter")
    importer.open_file(str(path))
    scene = importer.scene(importer.default_scene)
    transforms = scenetools.absolute_field_transformations3d(scene, trade.SceneField.MESH)
    chunks = []
    for mesh_id, transform in zip(scene.field(trade.SceneField.MESH), transforms):
        mesh = importer.mesh(mesh_id)
        if mesh.primitive != MeshPrimitive.TRIANGLES:
            raise ValueError(f"Expected triangles in {path}")
        indices = np.asarray(mesh.indices) if mesh.is_indexed else np.arange(mesh.vertex_count)
        faces = indices.reshape(-1, 3)
        if len(faces):
            vertices = np.asarray(mesh.attribute(trade.MeshAttribute.POSITION))
            matrix = np.asarray(transform)
            triangles = vertices[faces] @ matrix[:3, :3].T + matrix[:3, 3]
            # HM3D's Z-up asset coordinates -> Habitat's Y-up world coordinates.
            triangles = triangles[:, :, [0, 2, 1]].copy()
            triangles[:, :, 2] *= -1
            chunks.append(triangles)
    if not chunks:
        raise ValueError(f"No triangles found in {path}")
    return np.concatenate(chunks)


@lru_cache(maxsize=32)
def wall_free_map(scene_id, height, bounds, shape, *, mesh="semantic"):
    """Cache a binary visibility map per scene/height/grid (immutable tuple keys).

    Height is absolute world Y. Navigability is deliberately not an input.
    """
    bounds = np.asarray(bounds, dtype=float)
    if (bounds.shape != (2, 3) or not np.all(np.isfinite(bounds))
            or not np.isfinite(height) or len(shape) != 2 or min(shape) <= 0
            or np.any(bounds[1, [2, 0]] <= bounds[0, [2, 0]])):
        raise ValueError("Wall visibility requires finite height, ordered map bounds and positive shape")
    triangles = _scene_triangles(scene_id, mesh)
    y = triangles[:, :, 1]
    triangles = triangles[(y.min(axis=1) <= height) & (y.max(axis=1) >= height)]
    start = triangles
    end = np.roll(triangles, -1, axis=1)
    crossing = (start[:, :, 1] <= height) != (end[:, :, 1] <= height)
    a, b = start[crossing], end[crossing]
    points = a + ((height - a[:, 1]) / (b[:, 1] - a[:, 1]))[:, None] * (b - a)
    step = (bounds[1, [2, 0]] - bounds[0, [2, 0]]) / shape

    def grid_coords(points):
        # Same row/column convention as Habitat's maps.to_grid.
        return ((points[..., [2, 0]] - bounds[0, [2, 0]]) / step).astype(np.int32)[..., ::-1]

    free = np.ones(shape, np.uint8)
    for segment in grid_coords(points).reshape(-1, 2, 2):
        cv2.line(free, tuple(segment[0]), tuple(segment[1]), 0, 1)
    coplanar = triangles[np.all(triangles[:, :, 1] == height, axis=1)]
    for face in grid_coords(coplanar):
        cv2.fillConvexPoly(free, face, 0)
    free.setflags(write=False)
    return free
