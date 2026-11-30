"""
Enemy types and enemy instance for the tower defense simulation.
"""

from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np


@dataclass(frozen=True)
class EnemyType:
    """Static enemy type definition."""
    name: str
    hp: int
    speed: float      # tiles per second
    armour: float     # 0.0 to 1.0 (fraction of damage reduced)
    reward: int       # coins on kill
    leak_dmg: int     # base HP damage on leak


# Enemy type definitions per spec
ENEMY_TYPES = {
    'basic': EnemyType('Basic', hp=40, speed=1.0, armour=0.0, reward=5, leak_dmg=1),
    'fast': EnemyType('Fast', hp=25, speed=2.0, armour=0.0, reward=6, leak_dmg=1),
    'armoured': EnemyType('Armoured', hp=120, speed=0.8, armour=0.3, reward=12, leak_dmg=2),
    'boss': EnemyType('Boss', hp=800, speed=0.6, armour=0.2, reward=100, leak_dmg=10),
}

ENEMY_TYPE_LIST = ['basic', 'fast', 'armoured', 'boss']


@dataclass
class Enemy:
    """Runtime enemy instance."""
    etype: str
    path: List[Tuple[int, int]]   # list of (x, y) positions from spawn to base
    hp: int = field(init=False)
    max_hp: int = field(init=False)
    pos_idx: int = field(default=0, init=False)  # index along path
    pos: Tuple[float, float] = field(init=False)  # precise float position
    alive: bool = field(default=True, init=False)
    reached_base: bool = field(default=False, init=False)
    slow_timer: float = field(default=0.0, init=False)  # remaining slow duration
    slow_factor: float = field(default=1.0, init=False)  # slow effect multiplier (0.6 = 40% slow)
    speed_mult: float = field(default=1.0, init=False)  # director speed multiplier (separate from slow)

    def __post_init__(self):
        et = ENEMY_TYPES[self.etype]
        self.max_hp = et.hp
        self.hp = et.hp
        # Start at spawn position (first path tile)
        if self.path:
            self.pos = (float(self.path[0][0]), float(self.path[0][1]))

    @property
    def type_def(self) -> EnemyType:
        return ENEMY_TYPES[self.etype]

    @property
    def speed(self) -> float:
        return self.type_def.speed * self.slow_factor * self.speed_mult

    @property
    def is_at_base(self) -> bool:
        return self.pos_idx >= len(self.path) - 1

    def take_damage(self, damage: float) -> int:
        """Apply damage, return actual damage dealt (after armour)."""
        et = self.type_def
        actual_damage = damage * (1.0 - et.armour)
        actual_damage = max(0, actual_damage)
        self.hp = max(0, self.hp - int(actual_damage))
        if self.hp <= 0:
            self.alive = False
        return int(actual_damage)

    def apply_slow(self, factor: float, duration: float) -> None:
        """Apply slow effect. Does not stack - only refreshes if stronger/longer."""
        if factor < self.slow_factor:
            self.slow_factor = factor
            self.slow_timer = max(self.slow_timer, duration)

    def step(self, dt: float) -> bool:
        """
        Move enemy along path by dt seconds.
        Returns True if enemy reached base (leaked), False otherwise.
        """
        if not self.alive or self.reached_base:
            return False

        # Update slow timer
        if self.slow_timer > 0:
            self.slow_timer -= dt
            if self.slow_timer <= 0:
                self.slow_factor = 1.0
                self.slow_timer = 0.0

        # Move along path
        et = self.type_def
        distance_to_move = et.speed * dt

        while distance_to_move > 0 and self.pos_idx < len(self.path) - 1:
            # Current and next tile
            cx, cy = self.path[self.pos_idx]
            nx, ny = self.path[self.pos_idx + 1]

            # Distance to next tile center
            dx = nx - self.pos[0]
            dy = ny - self.pos[1]
            dist_to_next = (dx**2 + dy**2)**0.5

            if distance_to_move >= dist_to_next:
                # Reach next tile
                distance_to_move -= dist_to_next
                self.pos_idx += 1
                self.pos = (float(nx), float(ny))
            else:
                # Move partway to next tile
                if dist_to_next > 0:
                    self.pos = (
                        self.pos[0] + dx * (distance_to_move / dist_to_next),
                        self.pos[1] + dy * (distance_to_move / dist_to_next)
                    )
                distance_to_move = 0

        # Check if reached base (last tile)
        if self.pos_idx >= len(self.path) - 1:
            self.reached_base = True
            return True

        return False

    def distance_to_base(self) -> float:
        """Distance along path to base (for targeting)."""
        if self.pos_idx >= len(self.path) - 1:
            return 0.0
        # Remaining tiles to base (each tile = 1.0 distance)
        return len(self.path) - 1 - self.pos_idx


def create_wave_enemies(wave_no: int, path: List[Tuple[int, int]],
                        health_mult: float = 1.0, speed_mult: float = 1.0,
                        count_mult: float = 1.0) -> List[Enemy]:
    """
    Create enemies for a given wave number per spec.
    Director multiplies health, speed, count; never changes boss or wave number.
    """
    enemies = []

    # Wave composition per spec
    basic_count = int(wave_no * count_mult)
    fast_count = int((wave_no // 2) * count_mult) if wave_no >= 3 else 0
    armoured_count = int(((wave_no - 4) // 2) * count_mult) if wave_no >= 5 else 0
    boss_count = 1 if wave_no in (10, 15) else 0  # Boss never multiplied

    for _ in range(basic_count):
        e = Enemy('basic', path)
        e.max_hp = int(e.max_hp * health_mult)
        e.hp = e.max_hp
        e.speed_mult = speed_mult
        enemies.append(e)

    for _ in range(fast_count):
        e = Enemy('fast', path)
        e.max_hp = int(e.max_hp * health_mult)
        e.hp = e.max_hp
        e.speed_mult = speed_mult
        enemies.append(e)

    for _ in range(armoured_count):
        e = Enemy('armoured', path)
        e.max_hp = int(e.max_hp * health_mult)
        e.hp = e.max_hp
        e.speed_mult = speed_mult
        enemies.append(e)

    for _ in range(boss_count):
        e = Enemy('boss', path)
        e.max_hp = int(e.max_hp * health_mult)
        e.hp = e.max_hp
        e.speed_mult = speed_mult
        enemies.append(e)

    return enemies