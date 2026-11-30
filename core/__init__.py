"""
Core simulation package.
Headless, deterministic tower defense simulation.
"""

from core.grid import Grid, SPAWN_POS, BASE_POS, GRID_W, GRID_H, OPEN, BLOCKED, create_empty_grid, create_random_grid
from core.enemy import Enemy, EnemyType, ENEMY_TYPES, create_wave_enemies
from core.tower import Tower, TowerType, TOWER_TYPES, get_tower_cost, get_upgrade_cost
from core.wave import WaveState, WaveStats, create_wave_state, step_wave, compute_wave_stats, wave_clear_bonus
from core.sim import Simulation, create_simulation

__all__ = [
    'Grid', 'SPAWN_POS', 'BASE_POS', 'GRID_W', 'GRID_H', 'OPEN', 'BLOCKED',
    'create_empty_grid', 'create_random_grid',
    'Enemy', 'EnemyType', 'ENEMY_TYPES', 'create_wave_enemies',
    'Tower', 'TowerType', 'TOWER_TYPES', 'get_tower_cost', 'get_upgrade_cost',
    'WaveState', 'WaveStats', 'create_wave_state', 'step_wave', 'compute_wave_stats', 'wave_clear_bonus',
    'Simulation', 'create_simulation',
]