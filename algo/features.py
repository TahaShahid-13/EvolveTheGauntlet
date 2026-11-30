"""
Map feature extraction (8 features in specified order).
Used by GA fitness and ML models.
"""

from typing import List, Tuple, Dict
import numpy as np
from core.grid import Grid, DIRS4, SPAWN_POS, BASE_POS, OPEN, BLOCKED, GRID_W, GRID_H
from algo.astar import astar_path


FEATURE_NAMES = [
    'route_length',      # tiles on A* path
    'num_turns',         # direction changes along route
    'straightness',      # moves / Manhattan(S,B)
    'buildable_near_route',  # open non-route tiles within 2 tiles (square)
    'choke_points',      # route tiles with exactly 2 open neighbours
    'dead_ends',         # open off-route tiles with exactly 1 open neighbour
    'coverage',          # share of buildable tiles within 3 tiles of >= 3 route tiles
    'blocked_ratio',     # blocked / total
]


def compute_features(grid: Grid) -> Dict[str, float]:
    """
    Compute all 8 map features for a grid.
    Returns dict with feature names as keys.
    """
    # Get route
    route = astar_path(grid, SPAWN_POS, BASE_POS)
    if not route:
        # Invalid map - return zeros
        return {name: 0.0 for name in FEATURE_NAMES}

    route_set = set(route)
    route_length = len(route)

    # 1. route_length
    f_route_length = float(route_length)

    # 2. num_turns (direction changes)
    f_num_turns = _count_turns(route)

    # 3. straightness = moves / Manhattan(S,B)
    # moves = route_length - 1 (route_length counts tiles, moves count edges between tiles)
    manhattan_sb = abs(SPAWN_POS[0] - BASE_POS[0]) + abs(SPAWN_POS[1] - BASE_POS[1])
    f_straightness = (route_length - 1) / manhattan_sb if manhattan_sb > 0 else 0.0

    # 4. buildable_near_route: open non-route tiles within 2 tiles (square/chebyshev)
    f_buildable_near_route = _buildable_near_route(grid, route_set, radius=2)

    # 5. choke_points: route tiles with exactly 2 open neighbours
    f_choke_points = _count_choke_points(grid, route)

    # 6. dead_ends: open off-route tiles with exactly 1 open neighbour
    f_dead_ends = _count_dead_ends(grid, route_set)

    # 7. coverage: share of buildable tiles within 3 tiles of >= 3 route tiles
    f_coverage = _compute_coverage(grid, route_set, radius=3, min_route_neighbors=3)

    # 8. blocked_ratio
    f_blocked_ratio = grid.blocked_ratio()

    return {
        'route_length': f_route_length,
        'num_turns': f_num_turns,
        'straightness': f_straightness,
        'buildable_near_route': f_buildable_near_route,
        'choke_points': f_choke_points,
        'dead_ends': f_dead_ends,
        'coverage': f_coverage,
        'blocked_ratio': f_blocked_ratio,
    }


def _count_turns(route: List[Tuple[int, int]]) -> float:
    """Count direction changes along route."""
    if len(route) < 3:
        return 0.0

    turns = 0
    for i in range(1, len(route) - 1):
        prev = route[i - 1]
        curr = route[i]
        nxt = route[i + 1]

        dx1 = curr[0] - prev[0]
        dy1 = curr[1] - prev[1]
        dx2 = nxt[0] - curr[0]
        dy2 = nxt[1] - curr[1]

        if dx1 != dx2 or dy1 != dy2:
            turns += 1

    return float(turns)


def _buildable_near_route(grid: Grid, route_set: set, radius: int = 2) -> float:
    """Count open non-route tiles within Chebyshev distance radius of route."""
    count = 0
    for y in range(GRID_H):
        for x in range(GRID_W):
            pos = (x, y)
            if pos in route_set:
                continue
            if not grid.is_open(pos):
                continue
            # Check if within radius of any route tile (Chebyshev/square distance)
            for rx, ry in route_set:
                if max(abs(x - rx), abs(y - ry)) <= radius:
                    count += 1
                    break
    return float(count)


def _count_choke_points(grid: Grid, route: List[Tuple[int, int]]) -> float:
    """Count route tiles with exactly 2 open neighbours."""
    count = 0
    for pos in route:
        open_neighbors = sum(1 for n in grid.open_neighbors4(pos))
        if open_neighbors == 2:
            count += 1
    return float(count)


def _count_dead_ends(grid: Grid, route_set: set) -> float:
    """Count open off-route tiles with exactly 1 open neighbour."""
    count = 0
    for y in range(GRID_H):
        for x in range(GRID_W):
            pos = (x, y)
            if pos in route_set:
                continue
            if not grid.is_open(pos):
                continue
            open_neighbors = sum(1 for n in grid.open_neighbors4(pos))
            if open_neighbors == 1:
                count += 1
    return float(count)


def _compute_coverage(grid: Grid, route_set: set, radius: int = 3, min_route_neighbors: int = 3) -> float:
    """
    Share of buildable tiles within Chebyshev distance radius of >= min_route_neighbors route tiles.
    """
    buildable_tiles = []
    for y in range(GRID_H):
        for x in range(GRID_W):
            pos = (x, y)
            if pos in route_set:
                continue
            if grid.is_open(pos):
                buildable_tiles.append(pos)

    if not buildable_tiles:
        return 0.0

    covered = 0
    for pos in buildable_tiles:
        x, y = pos
        route_neighbors = 0
        for rx, ry in route_set:
            if max(abs(x - rx), abs(y - ry)) <= radius:
                route_neighbors += 1
                if route_neighbors >= min_route_neighbors:
                    covered += 1
                    break

    return covered / len(buildable_tiles)


def features_to_array(features: Dict[str, float]) -> np.ndarray:
    """Convert features dict to ordered numpy array."""
    return np.array([features[name] for name in FEATURE_NAMES], dtype=np.float32)


def compute_features_array(grid: Grid) -> np.ndarray:
    """Compute features and return as ordered numpy array."""
    return features_to_array(compute_features(grid))