"""
A* pathfinding with Manhattan heuristic.
Uses custom MinHeap. Skips stale entries (g > best_g[cur]).
Run once per map, enemies follow stored path.
"""

from typing import List, Tuple, Dict, Optional
from algo.heap import MinHeap
from core.grid import Grid, DIRS4, OPEN


def manhattan(a: Tuple[int, int], b: Tuple[int, int]) -> int:
    """Manhattan distance heuristic."""
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def astar_path(grid: Grid, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[List[Tuple[int, int]]]:
    """
    Find path from start to goal using A* with Manhattan heuristic.
    Returns list of positions including start and goal, or None if unreachable.
    Only traverses open tiles (4-neighbour).
    """
    if not grid.is_open(start) or not grid.is_open(goal):
        return None

    if start == goal:
        return [start]

    open_set = MinHeap()
    open_set.push(start, manhattan(start, goal))

    # g_score: cost from start to node
    g_score: Dict[Tuple[int, int], float] = {start: 0.0}
    # f_score: g + h
    f_score: Dict[Tuple[int, int], float] = {start: manhattan(start, goal)}
    # came_from: for path reconstruction
    came_from: Dict[Tuple[int, int], Tuple[int, int]] = {}

    while open_set:
        current_f, current = open_set.pop()

        # Skip stale entries (g > best_g)
        if current_f > f_score.get(current, float('inf')):
            continue

        if current == goal:
            # Reconstruct path
            path = [goal]
            while path[-1] != start:
                path.append(came_from[path[-1]])
            path.reverse()
            return path

        cx, cy = current
        for dx, dy in DIRS4:
            neighbor = (cx + dx, cy + dy)
            if not grid.is_open(neighbor):
                continue

            # Cost to neighbor (each step = 1)
            tentative_g = g_score[current] + 1.0

            if tentative_g < g_score.get(neighbor, float('inf')):
                came_from[neighbor] = current
                g_score[neighbor] = tentative_g
                f = tentative_g + manhattan(neighbor, goal)
                f_score[neighbor] = f
                open_set.push(neighbor, f)

    return None  # No path found


def astar_path_length(grid: Grid, start: Tuple[int, int], goal: Tuple[int, int]) -> Optional[int]:
    """Return path length (number of steps) or None if unreachable."""
    path = astar_path(grid, start, goal)
    return len(path) - 1 if path else None