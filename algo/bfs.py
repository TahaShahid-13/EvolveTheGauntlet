"""
Breadth-First Search for map validation.
4-neighbour, queue-based. Returns path if reachable, None otherwise.
O(V+E) where V = open tiles, E = edges between open tiles.
"""

from collections import deque
from typing import List, Tuple, Optional, Set
from core.grid import Grid, DIRS4, SPAWN_POS, BASE_POS


def bfs_path(grid: Grid, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    """
    Find shortest path from start to goal using BFS (4-neighbour).
    Returns list of positions including start and goal, or None if unreachable.
    """
    if not grid.is_open(start) or not grid.is_open(goal):
        return None

    if start == goal:
        return [start]

    queue = deque([start])
    visited: Set[Tuple[int, int]] = {start}
    parent: dict = {}

    while queue:
        current = queue.popleft()

        for neighbor in grid.open_neighbors4(current):
            if neighbor not in visited:
                visited.add(neighbor)
                parent[neighbor] = current
                queue.append(neighbor)

                if neighbor == goal:
                    # Reconstruct path
                    path = [goal]
                    while path[-1] != start:
                        path.append(parent[path[-1]])
                    path.reverse()
                    return path

    return None  # Unreachable


def is_valid_map(grid: Grid) -> bool:
    """Check if map is valid: base reachable from spawn via open tiles."""
    return bfs_path(grid, SPAWN_POS, BASE_POS) is not None


def bfs_distance(grid: Grid, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[int]:
    """Return shortest path length (number of steps) or None if unreachable."""
    path = bfs_path(grid, start, goal)
    return len(path) - 1 if path else None


def reachable_tiles(grid: Grid, start: Tuple[int, int]) -> Set[Tuple[int, int]]:
    """Return all tiles reachable from start via open tiles."""
    if not grid.is_open(start):
        return set()

    queue = deque([start])
    visited: Set[Tuple[int, int]] = {start}

    while queue:
        current = queue.popleft()
        for neighbor in grid.open_neighbors4(current):
            if neighbor not in visited:
                visited.add(neighbor)
                queue.append(neighbor)

    return visited