"""
Main simulation class for the tower defense game.
Headless, deterministic simulation with fixed time step.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Callable
import random
import copy

from core.grid import Grid, SPAWN_POS, BASE_POS, GRID_W, GRID_H, OPEN, BLOCKED
from core.enemy import Enemy, ENEMY_TYPES, create_wave_enemies
from core.tower import Tower, TOWER_TYPES, get_tower_cost, get_upgrade_cost
from core.wave import WaveState, WaveStats, create_wave_state, step_wave, compute_wave_stats, wave_clear_bonus
from algo.astar import astar_path


@dataclass
class SimulationState:
    """Complete simulation state for serialization/inspection."""
    hp: int
    coins: int
    wave: int
    max_waves: int
    towers: List[Dict]
    enemies: List[Dict]
    done: bool
    victory: bool
    path: List[Tuple[int, int]]


class Simulation:
    """
    Headless deterministic tower defense simulation.

    API per spec:
    - __init__(grid, spawn, base, seed=0, director=None, map_quality=0.5)
    - place_tower(kind, pos) -> bool
    - upgrade_tower(pos) -> bool
    - sell_tower(pos) -> bool
    - start_wave() -> None
    - step(dt) -> None
    - state() -> dict
    - wave_stats() -> dict
    - done property -> bool
    """

    MAX_WAVES = 15
    START_COINS = 200
    START_HP = 100
    FIXED_DT = 1/30  # Headless simulation runs at 1/30

    def __init__(self, grid: Grid, spawn: Tuple[int, int], base: Tuple[int, int],
                 seed: int = 0, director: Optional[Callable] = None, map_quality: float = 0.5):
        self.grid = grid
        self.spawn = spawn
        self.base = base
        self.seed = seed
        self.director = director
        self.map_quality = map_quality

        # Deterministic RNG
        self.rng = random.Random(seed)

        # Game state
        self.hp = self.START_HP
        self.coins = self.START_COINS
        self.wave_no = 0
        self.towers: List[Tower] = []
        self.wave_state: Optional[WaveState] = None
        self.last_wave_stats: Optional[WaveStats] = None
        self.sim_time = 0.0
        self.total_enemies_spawned = 0
        self.total_enemies_killed = 0
        self.total_enemies_leaked = 0

        # Compute path once per map (A*)
        self.path = astar_path(grid, spawn, base)
        if not self.path:
            raise ValueError("No valid path from spawn to base")

        # Director multipliers (set by director after each wave)
        self.health_mult = 1.0
        self.speed_mult = 1.0
        self.count_mult = 1.0

        # Adjust factor tracking (1.0 = director off)
        self.adjust_factor = 1.0

    @property
    def done(self) -> bool:
        return self.hp <= 0 or (self.wave_no >= self.MAX_WAVES and
                                (self.wave_state is None or self.wave_state.is_complete()))

    @property
    def victory(self) -> bool:
        # Victory only after wave 15 is fully cleared (wave_state is None/complete) with HP > 0
        # Matches the done property logic
        return (self.wave_no >= self.MAX_WAVES and
                (self.wave_state is None or self.wave_state.is_complete()) and
                self.hp > 0)

    def place_tower(self, kind: str, pos: Tuple[int, int]) -> bool:
        """Place a tower. Returns False if illegal/unaffordable."""
        # Validate tower type
        if kind not in TOWER_TYPES:
            return False

        # Validate position
        if not self.grid.in_bounds(pos):
            return False
        if not self.grid.is_open(pos):
            return False
        if pos == self.spawn or pos == self.base:
            return False
        if pos in self.path:
            return False  # Cannot place on route
        if any(t.pos == pos for t in self.towers):
            return False  # Already occupied

        # Check cost
        cost = get_tower_cost(kind)
        if self.coins < cost:
            return False

        # Place tower
        self.coins -= cost
        tower = Tower(kind, pos)
        self.towers.append(tower)
        return True

    def upgrade_tower(self, pos: Tuple[int, int]) -> bool:
        """Upgrade a tower at position. Returns False if illegal/unaffordable."""
        tower = self._get_tower_at(pos)
        if not tower:
            return False
        if not tower.can_upgrade():
            return False

        cost = tower.upgrade_cost
        if self.coins < cost:
            return False

        self.coins -= cost
        tower.upgrade()
        return True

    def sell_tower(self, pos: Tuple[int, int]) -> bool:
        """Sell a tower at position. Returns 50% of total invested."""
        tower = self._get_tower_at(pos)
        if not tower:
            return False

        self.coins += tower.sell_value
        self.towers.remove(tower)
        return True

    def _get_tower_at(self, pos: Tuple[int, int]) -> Optional[Tower]:
        for tower in self.towers:
            if tower.pos == pos:
                return tower
        return None

    def start_wave(self) -> None:
        """Start the next wave."""
        if self.wave_state is not None and not self.wave_state.is_complete():
            return  # Wave already in progress

        self.wave_no += 1
        if self.wave_no > self.MAX_WAVES:
            return

        # Apply director multipliers for this wave
        self.wave_state = create_wave_state(
            self.wave_no, self.path,
            self.health_mult, self.speed_mult, self.count_mult
        )
        self.sim_time = 0.0

    def step(self, dt: float) -> None:
        """Step simulation by dt seconds."""
        if self.wave_state is None:
            return
        if self.wave_state.is_complete():
            return

        # Track previous cumulative values to compute per-step deltas
        prev_hp_lost = self.wave_state.hp_lost
        prev_enemies_spawned = self.wave_state.enemies_spawned
        prev_enemies_killed = self.wave_state.enemies_killed
        prev_enemies_leaked = self.wave_state.enemies_leaked

        # Step wave (spawns, moves, towers attack)
        step_wave(self.wave_state, dt, self.towers, self.grid, self.sim_time)

        # Apply only the per-step delta for HP loss
        hp_lost_this_step = self.wave_state.hp_lost - prev_hp_lost
        self.hp -= hp_lost_this_step

        # Update totals with per-step deltas
        self.total_enemies_spawned += self.wave_state.enemies_spawned - prev_enemies_spawned
        self.total_enemies_killed += self.wave_state.enemies_killed - prev_enemies_killed
        self.total_enemies_leaked += self.wave_state.enemies_leaked - prev_enemies_leaked

        self.sim_time += dt

        # Check wave completion
        if self.wave_state.is_complete():
            self._finish_wave()

    def _finish_wave(self) -> None:
        """Process wave completion: bonus, director, reset."""
        # Wave clear bonus
        bonus = wave_clear_bonus(self.wave_no)
        self.coins += bonus
        self.wave_state.coins_earned += bonus

        # Compute wave stats
        self.last_wave_stats = compute_wave_stats(self.wave_state, self.towers, self.sim_time)
        self.last_wave_stats.unspent_coins = self.coins

        # Call director for next wave multipliers
        if self.director and self.wave_no < self.MAX_WAVES:
            director_input = self._director_features()
            multipliers = self.director(director_input)
            if multipliers:
                self.health_mult = multipliers.get('health_mult', 1.0)
                self.speed_mult = multipliers.get('speed_mult', 1.0)
                self.count_mult = multipliers.get('count_mult', 1.0)
                # Track adjust factor (1.0 means no director effect)
                self.adjust_factor = (self.health_mult + self.speed_mult + self.count_mult) / 3.0

        self.wave_state = None

    def _director_features(self) -> Dict:
        """Compute features for director (past only, no leakage)."""
        if not self.last_wave_stats:
            return {}

        ws = self.last_wave_stats
        return {
            'hp_lost_last': ws.hp_lost,
            'leaked_last': ws.enemies_leaked,
            'avg_ttk': ws.avg_ttk,
            'unspent_coins': self.coins,
            'tower_count': len(self.towers),
            'tower_value': ws.tower_value,
            'share_archer': ws.share_archer,
            'share_cannon': ws.share_cannon,
            'share_mage': ws.share_mage,
            'share_slow': ws.share_slow,
            'wave_no': self.wave_no,
            'map_quality': self.map_quality,
        }

    def state(self) -> Dict:
        """Return current state dict for GUI/inspection."""
        enemies_data = []
        for e in (self.wave_state.enemies if self.wave_state else []):
            if e.alive:
                enemies_data.append({
                    'type': e.etype,
                    'pos': e.pos,
                    'hp': e.hp,
                    'max_hp': e.max_hp,
                    'slow': e.slow_factor < 1.0,
                })

        towers_data = []
        for t in self.towers:
            towers_data.append({
                'type': t.ttype,
                'pos': t.pos,
                'level': t.level,
                'range': t.range,
                'cooldown': t.cooldown,
            })

        return {
            'hp': self.hp,
            'coins': self.coins,
            'wave': self.wave_no,
            'max_waves': self.MAX_WAVES,
            'towers': towers_data,
            'enemies': enemies_data,
            'done': self.done,
            'victory': self.victory,
            'path': self.path,
            'sim_time': self.sim_time,
        }

    def wave_stats(self) -> Dict:
        """Return telemetry of wave just finished."""
        if self.last_wave_stats is None:
            return {}
        ws = self.last_wave_stats
        return {
            'wave_no': ws.wave_no,
            'enemies_spawned': ws.enemies_spawned,
            'enemies_killed': ws.enemies_killed,
            'enemies_leaked': ws.enemies_leaked,
            'hp_lost': ws.hp_lost,
            'coins_earned': ws.coins_earned,
            'unspent_coins': ws.unspent_coins,
            'tower_value': ws.tower_value,
            'share_archer': ws.share_archer,
            'share_cannon': ws.share_cannon,
            'share_mage': ws.share_mage,
            'share_slow': ws.share_slow,
            'avg_ttk': ws.avg_ttk,
            'duration': ws.duration,
            'adjust_factor': self.adjust_factor,
        }

    def run_to_completion(self, max_steps: int = 100000) -> Dict:
        """Run simulation headless to completion (for bot playtesting)."""
        while not self.done and max_steps > 0:
            if self.wave_state is None and self.wave_no < self.MAX_WAVES:
                self.start_wave()
            self.step(self.FIXED_DT)
            max_steps -= 1

        return {
            'victory': self.victory,
            'final_hp': self.hp,
            'waves_survived': self.wave_no,
            'total_enemies_spawned': self.total_enemies_spawned,
            'total_enemies_killed': self.total_enemies_killed,
            'total_enemies_leaked': self.total_enemies_leaked,
            'final_coins': self.coins,
            'sim_seconds': self.sim_time,
            'adjust_factor': self.adjust_factor,
        }


def create_simulation(grid: Grid, seed: int = 0, director=None, map_quality: float = 0.5) -> Simulation:
    """Factory function to create simulation with standard spawn/base."""
    return Simulation(grid, SPAWN_POS, BASE_POS, seed, director, map_quality)