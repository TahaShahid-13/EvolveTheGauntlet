"""
Tower types and tower instance for the tower defense simulation.
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import math


@dataclass(frozen=True)
class TowerType:
    """Static tower type definition."""
    name: str
    cost: int
    range: float
    damage: float
    rate: float       # attacks per second
    effect: str       # 'single', 'area', 'armour_pierce', 'slow'
    area_radius: float = 0.0
    slow_factor: float = 0.0
    slow_duration: float = 0.0


# Tower type definitions per spec
TOWER_TYPES = {
    'archer': TowerType('Archer', cost=50, range=3.0, damage=8, rate=2.0,
                        effect='single'),
    'cannon': TowerType('Cannon', cost=100, range=2.5, damage=25, rate=0.7,
                        effect='area', area_radius=1.0),
    'mage': TowerType('Mage', cost=150, range=3.5, damage=40, rate=0.8,
                      effect='armour_pierce'),
    'slow': TowerType('Slow', cost=75, range=2.5, damage=0, rate=0.0,
                      effect='slow', slow_factor=0.6, slow_duration=2.0),  # 40% slow = 0.6x speed
}

TOWER_TYPE_LIST = ['archer', 'cannon', 'mage', 'slow']

# Upgrade constants
UPGRADE_COST_MULT = 1.2
UPGRADE_DMG_MULT = 1.3
UPGRADE_SLOW_RANGE_ADD = 0.5
SELL_RETURN_FRACTION = 0.5
MAX_UPGRADE_LEVEL = 3  # Base (1) + 2 upgrades = level 3

# Slow tower constants
SLOW_PULSE_INTERVAL = 0.5  # seconds between slow applications


@dataclass
class Tower:
    """Runtime tower instance."""
    ttype: str
    pos: Tuple[int, int]      # tile position (x, y)
    level: int = field(default=1, init=False)  # 1, 2, or 3
    cooldown: float = field(default=0.0, init=False)
    total_invested: int = field(init=False)
    slow_pulse_timer: float = field(default=0.0, init=False)  # for slow tower pulse

    def __post_init__(self):
        self.total_invested = TOWER_TYPES[self.ttype].cost
        if self.ttype == 'slow':
            self.slow_pulse_timer = SLOW_PULSE_INTERVAL

    @property
    def type_def(self) -> TowerType:
        return TOWER_TYPES[self.ttype]

    @property
    def range(self) -> float:
        base = self.type_def.range
        if self.ttype == 'slow' and self.level > 1:
            return base + UPGRADE_SLOW_RANGE_ADD * (self.level - 1)
        return base

    @property
    def damage(self) -> float:
        base = self.type_def.damage
        return base * (UPGRADE_DMG_MULT ** (self.level - 1))

    @property
    def rate(self) -> float:
        return self.type_def.rate

    @property
    def upgrade_cost(self) -> int:
        if self.level >= MAX_UPGRADE_LEVEL:
            return 0
        base = self.type_def.cost
        return int(base * UPGRADE_COST_MULT * self.level)

    @property
    def sell_value(self) -> int:
        return int(self.total_invested * SELL_RETURN_FRACTION)

    def can_upgrade(self) -> bool:
        return self.level < MAX_UPGRADE_LEVEL

    def upgrade(self) -> bool:
        if not self.can_upgrade():
            return False
        cost = self.upgrade_cost
        self.level += 1
        self.total_invested += cost
        return True

    def reset_cooldown(self):
        self.cooldown = 1.0 / self.rate if self.rate > 0 else float('inf')

    def step(self, dt: float, enemies: List['Enemy'], grid: 'Grid') -> List[Tuple['Enemy', float]]:
        """
        Process tower for dt seconds.
        Returns list of (enemy, damage_dealt) for enemies hit.
        """
        hits = []

        # Slow tower: applies slow on a fixed pulse, no damage
        if self.ttype == 'slow':
            self.slow_pulse_timer -= dt
            if self.slow_pulse_timer <= 0:
                self.slow_pulse_timer = SLOW_PULSE_INTERVAL
                for enemy in enemies:
                    if enemy.alive and self._in_range(enemy):
                        enemy.apply_slow(self.type_def.slow_factor, self.type_def.slow_duration)
            return hits

        self.cooldown -= dt
        if self.cooldown > 0:
            return hits

        # Find target: enemy closest to base among those in range
        target = self._find_target(enemies, grid)
        if target is None:
            return hits

        # Attack target
        damage = self._calculate_damage(target)
        actual = target.take_damage(damage)
        hits.append((target, actual))

        # Area effect for cannon: splash hits enemies within 1 tile of the TARGET
        if self.ttype == 'cannon':
            target_tile = (int(target.pos[0]), int(target.pos[1]))
            for enemy in enemies:
                if enemy is target or not enemy.alive:
                    continue
                enemy_tile = (int(enemy.pos[0]), int(enemy.pos[1]))
                # Check if enemy is within 1 tile (Chebyshev distance) of target
                if max(abs(enemy_tile[0] - target_tile[0]), abs(enemy_tile[1] - target_tile[1])) <= 1:
                    actual = enemy.take_damage(damage)
                    hits.append((enemy, actual))

        self.reset_cooldown()
        return hits

    def _find_target(self, enemies: List['Enemy'], grid: 'Grid') -> Optional['Enemy']:
        """Find enemy closest to base among those in range."""
        best = None
        best_dist = float('inf')

        for enemy in enemies:
            if not enemy.alive:
                continue
            if self._in_range(enemy):
                dist = enemy.distance_to_base()
                if dist < best_dist:
                    best_dist = dist
                    best = enemy
        return best

    def _in_range(self, enemy: 'Enemy') -> bool:
        """Check if enemy is within tower range."""
        ex, ey = enemy.pos
        tx, ty = self.pos
        dist = ((ex - tx)**2 + (ey - ty)**2)**0.5
        return dist <= self.range + 0.5  # +0.5 for tile center to center

    def _calculate_damage(self, enemy: 'Enemy') -> float:
        """Calculate damage against specific enemy."""
        if self.ttype == 'mage':
            # Ignores 50% armour
            return self.damage * (1.0 - enemy.type_def.armour * 0.5)
        return self.damage


def get_tower_cost(ttype: str) -> int:
    return TOWER_TYPES[ttype].cost


def get_upgrade_cost(ttype: str, current_level: int) -> int:
    if current_level >= MAX_UPGRADE_LEVEL:
        return 0
    base = TOWER_TYPES[ttype].cost
    return int(base * (UPGRADE_COST_MULT ** current_level))