"""
Bot playtester strategies and skills for automated playtesting.
Strategies: Greedy, Spread, Random
Skills: Careless, Average, Strong
"""

from typing import List, Tuple, Dict, Optional
import random
import numpy as np
from core.grid import Grid
from core.sim import Simulation, create_simulation
from core.tower import TOWER_TYPES, TOWER_TYPE_LIST, get_tower_cost
from algo.features import compute_features


class BotStrategy:
    """Base class for bot strategies."""

    def __init__(self, sim: Simulation):
        self.sim = sim
        self.grid = sim.grid
        self.path = sim.path

    def choose_build_position(self, tower_type: str, affordable_tiles: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        raise NotImplementedError

    def choose_tower_type(self, affordable_types: List[str]) -> Optional[str]:
        raise NotImplementedError


class GreedyStrategy(BotStrategy):
    """
    Greedy: rank buildable tiles by route tiles covered (within tower range).
    """

    def choose_build_position(self, tower_type: str, affordable_tiles: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if not affordable_tiles:
            return None

        tower_def = TOWER_TYPES[tower_type]
        tower_range = tower_def.range

        # Score each tile by how many route tiles it covers
        best_tile = None
        best_score = -1

        for tile in affordable_tiles:
            tx, ty = tile
            score = 0
            for rx, ry in self.path:
                dist = ((rx - tx)**2 + (ry - ty)**2)**0.5
                if dist <= tower_range + 0.5:
                    score += 1

            if score > best_score:
                best_score = score
                best_tile = tile

        return best_tile

    def choose_tower_type(self, affordable_types: List[str]) -> Optional[str]:
        # Prefer highest DPS per cost
        best_type = None
        best_value = -1

        for ttype in affordable_types:
            td = TOWER_TYPES[ttype]
            if td.rate > 0:
                dps = td.damage * td.rate
                value = dps / td.cost
            else:
                value = 0  # Slow tower

            if value > best_value:
                best_value = value
                best_type = ttype

        return best_type


class SpreadStrategy(BotStrategy):
    """
    Spread: divide route into equal segments, place one tower per segment.
    """

    def __init__(self, sim: Simulation):
        super().__init__(sim)
        self.segments = self._compute_segments()

    def _compute_segments(self, num_segments: int = 8) -> List[List[Tuple[int, int]]]:
        """Divide route into equal segments."""
        if not self.path:
            return []

        segment_len = max(1, len(self.path) // num_segments)
        segments = []
        for i in range(0, len(self.path), segment_len):
            segments.append(self.path[i:i + segment_len])
        return segments

    def choose_build_position(self, tower_type: str, affordable_tiles: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if not affordable_tiles or not self.segments:
            return None

        tower_def = TOWER_TYPES[tower_type]
        tower_range = tower_def.range

        # Find segment with least coverage
        best_tile = None
        best_score = float('inf')

        for segment in self.segments:
            # Count towers already covering this segment
            coverage = 0
            for tower in self.sim.towers:
                tx, ty = tower.pos
                for rx, ry in segment:
                    dist = ((rx - tx)**2 + (ry - ty)**2)**0.5
                    if dist <= tower.range + 0.5:
                        coverage += 1
                        break

            # Find best tile for this segment
            segment_center = segment[len(segment) // 2]
            for tile in affordable_tiles:
                tx, ty = tile
                dist = ((segment_center[0] - tx)**2 + (segment_center[1] - ty)**2)**0.5
                if dist <= tower_range + 0.5:
                    # Score = current coverage (want to minimize)
                    if coverage < best_score:
                        best_score = coverage
                        best_tile = tile

        return best_tile or random.choice(affordable_tiles)

    def choose_tower_type(self, affordable_types: List[str]) -> Optional[str]:
        # Balanced: prefer cannon for area, then archer
        for ttype in ['cannon', 'archer', 'mage', 'slow']:
            if ttype in affordable_types:
                return ttype
        return affordable_types[0] if affordable_types else None


class RandomStrategy(BotStrategy):
    """
    Random: pick random buildable tile near route.
    """

    def choose_build_position(self, tower_type: str, affordable_tiles: List[Tuple[int, int]]) -> Optional[Tuple[int, int]]:
        if not affordable_tiles:
            return None

        # Filter to tiles near route (within 3 tiles)
        near_route = []
        for tile in affordable_tiles:
            tx, ty = tile
            for rx, ry in self.path:
                if max(abs(tx - rx), abs(ty - ry)) <= 3:
                    near_route.append(tile)
                    break

        return random.choice(near_route) if near_route else random.choice(affordable_tiles)

    def choose_tower_type(self, affordable_types: List[str]) -> Optional[str]:
        return random.choice(affordable_types) if affordable_types else None


class BotSkill:
    """Bot skill level affecting decision making."""

    CARELESS = 'careless'
    AVERAGE = 'average'
    STRONG = 'strong'

    SKILL_PARAMS = {
        CARELESS: {'ignore_plan_prob': 0.40, 'delay_range': (6, 10), 'upgrade_prob': 0.1},
        AVERAGE: {'ignore_plan_prob': 0.15, 'delay_range': (2, 4), 'upgrade_prob': 0.3},
        STRONG: {'ignore_plan_prob': 0.03, 'delay_range': (0, 1), 'upgrade_prob': 0.7},
    }

    def __init__(self, skill: str):
        self.skill = skill
        self.params = self.SKILL_PARAMS[skill]

    def should_ignore_plan(self) -> bool:
        return random.random() < self.params['ignore_plan_prob']

    def get_delay(self) -> float:
        return random.uniform(*self.params['delay_range'])

    def should_upgrade(self) -> bool:
        return random.random() < self.params['upgrade_prob']


def get_strategy_class(name: str):
    strategies = {
        'greedy': GreedyStrategy,
        'spread': SpreadStrategy,
        'random': RandomStrategy,
    }
    return strategies.get(name.lower(), GreedyStrategy)


class BotPlayer:
    """
    Bot player that plays a full game using a strategy and skill.
    Returns game results for data generation.
    """

    def __init__(self, strategy_name: str, skill: str, seed: int = 0):
        self.strategy_name = strategy_name
        self.skill = BotSkill(skill)
        self.seed = seed
        self.rng = random.Random(seed)

    def play(self, grid: Grid, director=None, max_waves: int = 15) -> Dict:
        """Play a full game and return results."""
        sim = create_simulation(grid, self.seed, director)

        # Create strategy instance
        strategy_class = get_strategy_class(self.strategy_name)
        strategy = strategy_class(sim)

        wave_results = []

        while not sim.done and sim.wave_no < max_waves:
            # Start wave
            sim.start_wave()

            # Build phase: spend coins before wave
            self._build_phase(sim, strategy)

            # Run wave to completion
            while sim.wave_state and not sim.wave_state.is_complete() and not sim.done:
                sim.step(Simulation.FIXED_DT)

            # Record wave stats
            if sim.last_wave_stats:
                wave_results.append(sim.wave_stats())

        # Final result
        return {
            'victory': sim.victory,
            'final_hp': sim.hp,
            'waves_survived': sim.wave_no,
            'total_enemies_spawned': sim.total_enemies_spawned,
            'total_enemies_killed': sim.total_enemies_killed,
            'total_enemies_leaked': sim.total_enemies_leaked,
            'final_coins': sim.coins,
            'sim_seconds': sim.sim_time,
            'adjust_factor': sim.adjust_factor,
            'wave_results': wave_results,
            'strategy': self.strategy_name,
            'skill': self.skill.skill,
            'seed': self.seed,
        }

    def _build_phase(self, sim: Simulation, strategy: BotStrategy) -> None:
        """Spend coins on towers before wave starts."""
        # Get affordable tower types
        affordable_types = [t for t in TOWER_TYPE_LIST if get_tower_cost(t) <= sim.coins]
        if not affordable_types:
            return

        # Get buildable tiles (open, not on path, no tower)
        buildable = []
        for y in range(sim.grid.data.shape[0]):
            for x in range(sim.grid.data.shape[1]):
                pos = (x, y)
                if (sim.grid.is_open(pos) and
                    pos not in sim.path and
                    pos != sim.spawn and
                    pos != sim.base and
                    not any(t.pos == pos for t in sim.towers)):
                    buildable.append(pos)

        if not buildable:
            return

        # Try to build towers while we have coins
        max_iterations = 10  # Prevent infinite loop
        for _ in range(max_iterations):
            affordable_types = [t for t in TOWER_TYPE_LIST if get_tower_cost(t) <= sim.coins]
            if not affordable_types or not buildable:
                break

            # Choose tower type
            tower_type = strategy.choose_tower_type(affordable_types)
            if not tower_type:
                break

            # Choose position
            pos = strategy.choose_build_position(tower_type, buildable)
            if not pos:
                break

            # Place tower
            if sim.place_tower(tower_type, pos):
                buildable.remove(pos)

                # Maybe upgrade immediately
                if self.skill.should_upgrade() and sim.coins >= get_tower_cost(tower_type) * 1.2:
                    sim.upgrade_tower(pos)

            # Skill delay simulation (in real game this would be time)
            # Here we just continue


def run_bot_game(grid: Grid, strategy: str, skill: str, seed: int = 0,
                 director=None, adjust_factor: float = 1.0) -> Dict:
    """Convenience function to run a single bot game."""
    bot = BotPlayer(strategy, skill, seed)
    return bot.play(grid, director)


# Strategy and skill combinations for data generation
STRATEGIES = ['greedy', 'spread', 'random']
SKILLS = ['careless', 'average', 'strong']