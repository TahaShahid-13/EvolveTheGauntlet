"""
Grid representation for the tower defense game.
Grid is 20 cols x 12 rows. Tiles are open (0) or blocked (1).
Spawn (S) at left edge middle row, Base (B) at right edge middle row.
"""

from typing import Tuple, List
import numpy as np

# Grid constants
GRID_W = 20
GRID_H = 12
SPAWN_POS = (0, GRID_H // 2)   # (col, row) = (0, 6)
BASE_POS = (GRID_W - 1, GRID_H // 2)  # (19, 6)

# Tile types
OPEN = 0
BLOCKED = 1

# 4-neighbour directions: up, right, down, left
DIRS4 = [(0, -1), (1, 0), (0, 1), (-1, 0)]


class Grid:
    """2D grid with open/blocked tiles, spawn and base positions fixed."""

    def __init__(self, data: np.ndarray = None):
        if data is None:
            # Empty grid: all open except spawn/base are always open
            self.data = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
        else:
            assert data.shape == (GRID_H, GRID_W), f"Expected {(GRID_H, GRID_W)}, got {data.shape}"
            self.data = data.copy()
            # Ensure spawn and base are always open
            self.data[SPAWN_POS[1], SPAWN_POS[0]] = OPEN
            self.data[BASE_POS[1], BASE_POS[0]] = OPEN

    @property
    def shape(self) -> Tuple[int, int]:
        return (GRID_W, GRID_H)

    def in_bounds(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        return 0 <= x < GRID_W and 0 <= y < GRID_H

    def is_open(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        return self.in_bounds(pos) and self.data[y, x] == OPEN

    def is_blocked(self, pos: Tuple[int, int]) -> bool:
        x, y = pos
        return self.in_bounds(pos) and self.data[y, x] == BLOCKED

    def set_blocked(self, pos: Tuple[int, int], blocked: bool = True) -> None:
        if not self.in_bounds(pos):
            return
        # Never block spawn or base
        if pos == SPAWN_POS or pos == BASE_POS:
            return
        self.data[pos[1], pos[0]] = BLOCKED if blocked else OPEN

    def neighbors4(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Return valid 4-neighbour positions that are in bounds."""
        x, y = pos
        result = []
        for dx, dy in DIRS4:
            nx, ny = x + dx, y + dy
            if 0 <= nx < GRID_W and 0 <= ny < GRID_H:
                result.append((nx, ny))
        return result

    def open_neighbors4(self, pos: Tuple[int, int]) -> List[Tuple[int, int]]:
        """Return valid 4-neighbour positions that are open tiles."""
        return [n for n in self.neighbors4(pos) if self.is_open(n)]

    def copy(self) -> 'Grid':
        return Grid(self.data.copy())

    def __eq__(self, other: 'Grid') -> bool:
        if not isinstance(other, Grid):
            return False
        return np.array_equal(self.data, other.data)

    def __hash__(self) -> int:
        return hash(self.data.tobytes())

    def to_list(self) -> List[List[int]]:
        return self.data.tolist()

    @classmethod
    def from_list(cls, data: List[List[int]]) -> 'Grid':
        return cls(np.array(data, dtype=np.uint8))

    def blocked_ratio(self) -> float:
        """Fraction of tiles that are blocked (excluding spawn/base)."""
        total = GRID_W * GRID_H - 2  # exclude spawn and base
        blocked = np.sum(self.data) - (self.data[SPAWN_POS[1], SPAWN_POS[0]] + self.data[BASE_POS[1], BASE_POS[0]])
        return blocked / total

    def __str__(self) -> str:
        chars = {OPEN: '.', BLOCKED: '#'}
        rows = []
        for y in range(GRID_H):
            row = []
            for x in range(GRID_W):
                if (x, y) == SPAWN_POS:
                    row.append('S')
                elif (x, y) == BASE_POS:
                    row.append('B')
                else:
                    row.append(chars[self.data[y, x]])
            rows.append(''.join(row))
        return '\n'.join(rows)


def create_empty_grid() -> Grid:
    """Create a completely open grid (only spawn/base fixed)."""
    return Grid()


def create_random_grid(blocked_prob: float = 0.3, seed: int = None) -> Grid:
    """Create a random grid with given blocked probability, guaranteeing a valid path."""
    from algo.bfs import is_valid_map
    from algo.astar import astar_path

    if seed is not None:
        np.random.seed(seed)

    for _ in range(100):  # Max attempts
        data = np.zeros((GRID_H, GRID_W), dtype=np.uint8)
        mask = np.random.random((GRID_H, GRID_W)) < blocked_prob
        data[mask] = BLOCKED
        data[SPAWN_POS[1], SPAWN_POS[0]] = OPEN
        data[BASE_POS[1], BASE_POS[0]] = OPEN
        grid = Grid(data)
        if is_valid_map(grid):
            path = astar_path(grid, SPAWN_POS, BASE_POS)
            if path and len(path) >= 20:
                return grid

    # Fallback: empty grid
    return Grid()