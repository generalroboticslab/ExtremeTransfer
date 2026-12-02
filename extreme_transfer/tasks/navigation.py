"""Shared grid-navigation geometry."""

import numpy as np
from numba import boolean, float32, int32, njit


def relative_angle(agent_pos, agent_angle, goal_pos):
    delta = goal_pos - agent_pos
    goal_angle = np.arctan2(delta[1], delta[0])
    angle = goal_angle - np.deg2rad(agent_angle)
    return -((angle + np.pi) % (2 * np.pi) - np.pi)


@njit
def _heap_push(distances, xs, ys, size, distance, x, y):
    distances[size], xs[size], ys[size] = distance, x, y
    position = size
    size += 1
    while position > 0:
        parent = (position - 1) // 2
        if distances[parent] <= distances[position]:
            break
        distances[parent], distances[position] = (
            distances[position],
            distances[parent],
        )
        xs[parent], xs[position] = xs[position], xs[parent]
        ys[parent], ys[position] = ys[position], ys[parent]
        position = parent
    return size


@njit
def _heap_pop(distances, xs, ys, size):
    distance, x, y = distances[0], xs[0], ys[0]
    size -= 1
    distances[0], xs[0], ys[0] = distances[size], xs[size], ys[size]
    position = 0
    while True:
        left, right = 2 * position + 1, 2 * position + 2
        smallest = position
        if left < size and distances[left] < distances[smallest]:
            smallest = left
        if right < size and distances[right] < distances[smallest]:
            smallest = right
        if smallest == position:
            break
        distances[position], distances[smallest] = (
            distances[smallest],
            distances[position],
        )
        xs[position], xs[smallest] = xs[smallest], xs[position]
        ys[position], ys[smallest] = ys[smallest], ys[position]
        position = smallest
    return distance, x, y, size


@njit
def dijkstra_multi_source_numba(traversable_mask, goals, goal_distances):
    """Return an eight-connected distance field from weighted goal cells."""
    height, width = traversable_mask.shape
    distance_map = np.full((height, width), np.inf, dtype=np.float32)
    visited = np.zeros((height, width), dtype=boolean)
    capacity = 9 * width * height
    heap_distances = np.empty(capacity, dtype=float32)
    heap_x = np.empty(capacity, dtype=int32)
    heap_y = np.empty(capacity, dtype=int32)
    heap_size = 0

    for index in range(len(goals)):
        goal_x, goal_y = goals[index]
        distance = goal_distances[index]
        if distance < distance_map[goal_y, goal_x]:
            distance_map[goal_y, goal_x] = distance
            heap_size = _heap_push(
                heap_distances,
                heap_x,
                heap_y,
                heap_size,
                distance,
                goal_x,
                goal_y,
            )
    neighbors = np.array(
        [
            [-1, 0],
            [1, 0],
            [0, -1],
            [0, 1],
            [-1, -1],
            [-1, 1],
            [1, -1],
            [1, 1],
        ],
        dtype=int32,
    )
    costs = np.array(
        [1, 1, 1, 1, np.sqrt(2), np.sqrt(2), np.sqrt(2), np.sqrt(2)],
        dtype=float32,
    )

    while heap_size:
        distance, x, y, heap_size = _heap_pop(heap_distances, heap_x, heap_y, heap_size)
        if visited[y, x]:
            continue
        visited[y, x] = True
        for index in range(8):
            next_x = x + neighbors[index, 0]
            next_y = y + neighbors[index, 1]
            if not (0 <= next_x < width and 0 <= next_y < height):
                continue
            if not traversable_mask[next_y, next_x] or visited[next_y, next_x]:
                continue
            candidate = distance + costs[index]
            if candidate < distance_map[next_y, next_x]:
                distance_map[next_y, next_x] = candidate
                heap_size = _heap_push(
                    heap_distances,
                    heap_x,
                    heap_y,
                    heap_size,
                    candidate,
                    next_x,
                    next_y,
                )
    return distance_map


@njit
def dijkstra_numba(traversable_mask, goal):
    """Return an eight-connected geodesic distance field from one goal."""
    goals = np.empty((1, 2), dtype=np.int32)
    goals[0, 0], goals[0, 1] = goal
    return dijkstra_multi_source_numba(
        traversable_mask, goals, np.zeros(1, dtype=np.float32)
    )


@njit
def wall_visibility_mask_numba(free_space, view_mask, origin=None):
    """Cast wall visibility from the bottom-center camera or an explicit (x, y)."""
    height, width = free_space.shape
    visibility = np.zeros_like(free_space)
    origin_x, origin_y = (width // 2, height) if origin is None else origin
    if origin is not None:
        if not (0 <= origin_x < width and 0 <= origin_y < height):
            return visibility
        if free_space[origin_y, origin_x] == 0:
            return visibility
        visibility[origin_y, origin_x] = 255
    side_rows = height - 1
    ray_count = width + 2 * side_rows + (width if origin is not None else 0)
    for ray in range(ray_count):
        if ray < width:
            target_x, target_y = ray, 0
        elif ray < width + side_rows:
            target_x, target_y = 0, ray - width + 1
        elif ray < width + 2 * side_rows:
            target_x = width - 1
            target_y = ray - width - side_rows + 1
        else:
            target_x, target_y = ray - width - 2 * side_rows, height - 1
        if view_mask[target_y, target_x] == 0:
            continue
        delta_y = target_y - origin_y
        steps = max(abs(target_x - origin_x), abs(delta_y))
        previous_x, previous_y = origin_x, origin_y
        for step in range(1, steps + 1):
            y = int(np.floor(origin_y + step * delta_y / steps + 0.5))
            x = int(np.floor(origin_x + step * (target_x - origin_x) / steps + 0.5))
            if y == height:
                continue
            # A diagonal step must not slip between touching wall pixels.
            if (free_space[y, x] != 0 and previous_y < height
                    and x != previous_x and y != previous_y):
                if free_space[previous_y, x] == 0 or free_space[y, previous_x] == 0:
                    break
            previous_x, previous_y = x, y
            visibility[y, x] = 255
            if free_space[y, x] == 0:
                break
    return visibility
