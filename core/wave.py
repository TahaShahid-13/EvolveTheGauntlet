"""
Wave management for the tower defense simulation.
Handles wave composition, spawning, and wave completion logic.
"""

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from core.enemy import Enemy, create_wave_enemies, ENEMY_TYPES


@dataclass
class WaveStats:
    """Telemetry for a completed wave."""
    wave_no: int
    enemies_spawned: int
    enemies_killed: int
    enemies_leaked: int
    hp_lost: int
    coins_earned: int
    towers_built: int
    towers_upgraded: int
    towers_sold: int
    unspent_coins: int
    tower_value: int
    share_archer: float
    share_cannon: float
    share_mage: float
    share_slow: float
    avg_ttk: float  # average time to kill
    duration: float
    tower_count: int = 0  # Number of towers at end of wave


@dataclass
class WaveState:
    """Runtime state of current wave."""
    wave_no: int
    enemies: List[Enemy] = field(default_factory=list)
    spawn_queue: List[Enemy] = field(default_factory=list)
    spawn_timer: float = 0.0
    spawn_interval: float = 0.5  # seconds between spawns
    enemies_spawned: int = 0
    enemies_killed: int = 0
    enemies_leaked: int = 0
    hp_lost: int = 0
    coins_earned: int = 0
    start_time: float = 0.0

    def is_complete(self) -> bool:
        return (self.enemies_spawned >= len(self.spawn_queue) and
                len(self.enemies) == 0)


def create_wave_state(wave_no: int, path: List[Tuple[int, int]],
                      health_mult: float = 1.0, speed_mult: float = 1.0,
                      count_mult: float = 1.0) -> WaveState:
    """Create a new wave state with enemies ready to spawn."""
    enemies = create_wave_enemies(wave_no, path, health_mult, speed_mult, count_mult)
    return WaveState(
        wave_no=wave_no,
        spawn_queue=enemies,
        spawn_timer=0.0,
    )


def step_wave(state: WaveState, dt: float, towers: List['Tower'], grid: 'Grid',
              sim_time: float) -> List[Tuple[Enemy, float]]:
    """
    Step the wave: spawn enemies, move them, process tower attacks.
    Returns list of all (enemy, damage) hits this step.
    """
    from core.tower import Tower  # Avoid circular import
    all_hits = []

    # Spawn enemies
    state.spawn_timer += dt
    while state.spawn_timer >= state.spawn_interval and state.spawn_queue:
        enemy = state.spawn_queue.pop(0)
        state.enemies.append(enemy)
        state.enemies_spawned += 1
        state.spawn_timer -= state.spawn_interval

    # Step enemies
    leaked_enemies = []
    for enemy in state.enemies:
        if enemy.alive:
            leaked = enemy.step(dt)
            if leaked:
                leaked_enemies.append(enemy)

    # Process leaks
    for enemy in leaked_enemies:
        state.enemies.remove(enemy)
        state.enemies_leaked += 1
        state.hp_lost += enemy.type_def.leak_dmg
        state.coins_earned += 0  # No reward for leaks

    # Tower attacks
    for tower in towers:
        hits = tower.step(dt, state.enemies, grid)
        all_hits.extend(hits)

    # Process kills
    dead_enemies = [e for e in state.enemies if not e.alive]
    for enemy in dead_enemies:
        state.enemies.remove(enemy)
        state.enemies_killed += 1
        state.coins_earned += enemy.type_def.reward

    return all_hits


def compute_wave_stats(state: WaveState, towers: List['Tower'],
                       sim_time: float) -> WaveStats:
    """Compute telemetry for completed wave."""
    # Tower composition shares
    total_towers = len(towers)
    if total_towers > 0:
        share_archer = sum(1 for t in towers if t.ttype == 'archer') / total_towers
        share_cannon = sum(1 for t in towers if t.ttype == 'cannon') / total_towers
        share_mage = sum(1 for t in towers if t.ttype == 'mage') / total_towers
        share_slow = sum(1 for t in towers if t.ttype == 'slow') / total_towers
    else:
        share_archer = share_cannon = share_mage = share_slow = 0.0

    # Tower value
    tower_value = sum(t.total_invested for t in towers)

    # Average time to kill (simplified: wave duration / kills)
    avg_ttk = sim_time / max(1, state.enemies_killed)

    return WaveStats(
        wave_no=state.wave_no,
        enemies_spawned=state.enemies_spawned,
        enemies_killed=state.enemies_killed,
        enemies_leaked=state.enemies_leaked,
        hp_lost=state.hp_lost,
        coins_earned=state.coins_earned,
        towers_built=0,  # Would need tracking
        towers_upgraded=0,
        towers_sold=0,
        unspent_coins=0,  # Filled by simulation
        tower_value=tower_value,
        share_archer=share_archer,
        share_cannon=share_cannon,
        share_mage=share_mage,
        share_slow=share_slow,
        avg_ttk=avg_ttk,
        duration=sim_time,
        tower_count=total_towers,  # New field for director features
    )


# Wave clear bonus per spec: 20 + wave_no coins
def wave_clear_bonus(wave_no: int) -> int:
    return 20 + wave_no