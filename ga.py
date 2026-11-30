"""
Genetic Algorithm for map evolution.
Chromosome = 12x20 array of 0/1, S and B fixed open.
Population 40, tournament size 3, crossover 0.8, mutation 0.02, elitism 2.
Stop after 50 generations or no improvement for 10.
Fitness = 0.5*rule_score + 0.4*ML_quality + 0.1*diversity.
Anti-exploit guards: re-simulate top 5 every 10 gens.
"""

from typing import List, Tuple, Dict, Optional, Callable
import numpy as np
import random
import copy
import hashlib
import csv
from pathlib import Path

from core.grid import Grid, SPAWN_POS, BASE_POS, OPEN, BLOCKED, GRID_W, GRID_H
from algo.bfs import bfs_path, is_valid_map
from algo.astar import astar_path
from algo.features import compute_features, FEATURE_NAMES

# Import bot playtester for anti-exploit revalidation
try:
    from ml.bot import run_bot_game, STRATEGIES, SKILLS
except ImportError:
    # Handle circular import or missing module
    run_bot_game = None
    STRATEGIES = ['greedy', 'spread', 'random']
    SKILLS = ['careless', 'average', 'strong']


# GA Parameters
POPULATION_SIZE = 40
TOURNAMENT_SIZE = 3
CROSSOVER_PROB = 0.8
MUTATION_RATE = 0.02  # per tile
ELITISM = 2
MAX_GENERATIONS = 50
NO_IMPROVEMENT_LIMIT = 10
VALID_ROUTE_MIN_LENGTH = 20
REVALIDATE_EVERY = 10  # generations
REVALIDATE_TOP_K = 5
CROSSOVER_RETRIES = 10
MUTATION_RETRIES = 10


# Fitness weights
W_RULE = 0.5
W_ML = 0.4
W_DIVERSITY = 0.1

# Rule score weights
W_ROUTE_LEN = 0.4
W_TURNS = 0.2
W_BUILDABLE = 0.4


class Individual:
    """GA individual: a grid (chromosome) with fitness and metadata."""

    def __init__(self, grid: Grid, generation: int = 0):
        self.grid = grid
        self.generation = generation
        self.fitness = 0.0
        self.rule_score = 0.0
        self.ml_quality = 0.0
        self.diversity = 0.0
        self.features: Dict[str, float] = {}
        self.valid = False
        self.route: List[Tuple[int, int]] = []
        self.hash = self._compute_hash()

    def _compute_hash(self) -> str:
        """Hash of grid for deduplication."""
        data = self.grid.data.tobytes()
        return hashlib.md5(data).hexdigest()[:16]

    def evaluate(self, ml_model=None, population: List['Individual'] = None) -> float:
        """Compute fitness. ml_model predicts quality from features."""
        # Validate map
        self.route = astar_path(self.grid, SPAWN_POS, BASE_POS)
        self.valid = (self.route is not None and len(self.route) >= VALID_ROUTE_MIN_LENGTH)

        if not self.valid:
            self.fitness = 0.0
            return 0.0

        # Compute features
        self.features = compute_features(self.grid)

        # Rule score
        self.rule_score = self._compute_rule_score()

        # ML quality (0-1)
        if ml_model is not None:
            try:
                features_arr = np.array([self.features[name] for name in FEATURE_NAMES]).reshape(1, -1)
                pred = ml_model.predict(features_arr)[0]
                self.ml_quality = float(np.clip(pred, 0.0, 1.0))
            except Exception:
                self.ml_quality = 0.5  # fallback
        else:
            self.ml_quality = 0.5  # neutral when no model

        # Diversity
        self.diversity = self._compute_diversity(population) if population else 0.5

        # Combined fitness
        self.fitness = (W_RULE * self.rule_score +
                        W_ML * self.ml_quality +
                        W_DIVERSITY * self.diversity)

        return self.fitness

    def _compute_rule_score(self) -> float:
        """Rule-based fitness component (clipped to [0,1] per term)."""
        route_len = self.features['route_length']
        turns = self.features['num_turns']
        buildable = self.features['buildable_near_route']

        term1 = min(route_len / 60.0, 1.0) * W_ROUTE_LEN
        term2 = min(turns / 12.0, 1.0) * W_TURNS
        term3 = min(buildable / 120.0, 1.0) * W_BUILDABLE

        return term1 + term2 + term3

    def _compute_diversity(self, population: List['Individual']) -> float:
        """Mean fraction of tiles differing from rest of population."""
        if not population or len(population) <= 1:
            return 0.5

        total_diff = 0
        count = 0
        for other in population:
            if other is self:
                continue
            diff = np.sum(self.grid.data != other.grid.data)
            total_diff += diff / (GRID_W * GRID_H)
            count += 1

        return total_diff / count if count > 0 else 0.5


def create_random_individual(generation: int = 0, blocked_prob: float = 0.3) -> Individual:
    """Create individual with random blocked tiles (20-35% blocked)."""
    # Adjust blocked_prob to be in 20-35% range
    blocked_prob = random.uniform(0.20, 0.35)
    grid = Grid()
    data = grid.data.copy()
    mask = np.random.random((GRID_H, GRID_W)) < blocked_prob
    data[mask] = BLOCKED
    # Ensure spawn and base are open
    data[SPAWN_POS[1], SPAWN_POS[0]] = OPEN
    data[BASE_POS[1], BASE_POS[0]] = OPEN
    grid = Grid(data)
    return Individual(grid, generation)


def create_serpentine_seed(generation: int = 0) -> Individual:
    """Create a serpentine (snake-like) map seed for diversity."""
    grid = Grid()
    data = grid.data.copy()

    # Create a winding path from left to right
    y = GRID_H // 2
    for x in range(GRID_W):
        # Add some vertical variation
        if x % 3 == 0 and x > 0 and x < GRID_W - 1:
            y += random.choice([-1, 1])
            y = max(1, min(GRID_H - 2, y))
        data[y, x] = OPEN

    # Block some tiles randomly around the path
    for y in range(GRID_H):
        for x in range(GRID_W):
            if data[y, x] == OPEN and (x, y) != SPAWN_POS and (x, y) != BASE_POS:
                if random.random() < 0.3:
                    data[y, x] = BLOCKED

    # Ensure spawn/base open
    data[SPAWN_POS[1], SPAWN_POS[0]] = OPEN
    data[BASE_POS[1], BASE_POS[0]] = OPEN

    grid = Grid(data)
    return Individual(grid, generation)


def tournament_selection(population: List[Individual], tournament_size: int = TOURNAMENT_SIZE) -> Individual:
    """Select individual via tournament selection."""
    contestants = random.sample(population, min(tournament_size, len(population)))
    return max(contestants, key=lambda ind: ind.fitness)


def crossover(parent1: Individual, parent2: Individual) -> Tuple[Individual, Individual]:
    """
    Crossover at random column: left of A + right of B.
    Retry up to CROSSOVER_RETRIES times for valid offspring.
    """
    for _ in range(CROSSOVER_RETRIES):
        col = random.randint(1, GRID_W - 2)  # Not at edges

        # Child 1: left from parent1, right from parent2
        data1 = parent1.grid.data.copy()
        data1[:, col:] = parent2.grid.data[:, col:]

        # Child 2: left from parent2, right from parent1
        data2 = parent2.grid.data.copy()
        data2[:, col:] = parent1.grid.data[:, col:]

        # Ensure spawn/base open
        data1[SPAWN_POS[1], SPAWN_POS[0]] = OPEN
        data1[BASE_POS[1], BASE_POS[0]] = OPEN
        data2[SPAWN_POS[1], SPAWN_POS[0]] = OPEN
        data2[BASE_POS[1], BASE_POS[0]] = OPEN

        child1 = Individual(Grid(data1))
        child2 = Individual(Grid(data2))

        if child1.valid and child2.valid:
            return child1, child2

    # Fallback: return copies of parents (not originals) with generation reset to 0
    # Caller will set generation appropriately
    child1 = copy.deepcopy(parent1)
    child2 = copy.deepcopy(parent2)
    child1.generation = 0
    child2.generation = 0
    return child1, child2


def mutate(individual: Individual, mutation_rate: float = MUTATION_RATE) -> Individual:
    """
    Mutate each tile with probability mutation_rate.
    Retry up to MUTATION_RETRIES times for valid offspring.
    """
    for _ in range(MUTATION_RETRIES):
        data = individual.grid.data.copy()

        for y in range(GRID_H):
            for x in range(GRID_W):
                pos = (x, y)
                if pos == SPAWN_POS or pos == BASE_POS:
                    continue
                if random.random() < mutation_rate:
                    data[y, x] = BLOCKED if data[y, x] == OPEN else OPEN

        # Ensure spawn/base open
        data[SPAWN_POS[1], SPAWN_POS[0]] = OPEN
        data[BASE_POS[1], BASE_POS[0]] = OPEN

        child = Individual(Grid(data))
        if child.valid:
            return child

    # Fallback: return copy of original (not original) with generation reset
    # Caller will set generation appropriately
    child = copy.deepcopy(individual)
    child.generation = 0
    return child


def initialize_population(generation: int = 0, ml_model=None) -> List[Individual]:
    """Initialize population: random + serpentine seeds."""
    population = []

    # 70% random, 30% serpentine seeds
    n_random = int(POPULATION_SIZE * 0.7)
    n_serpentine = POPULATION_SIZE - n_random

    for _ in range(n_random):
        population.append(create_random_individual(generation))

    for _ in range(n_serpentine):
        population.append(create_serpentine_seed(generation))

    # Evaluate all
    for ind in population:
        ind.evaluate(ml_model, population)

    # Filter valid only
    population = [ind for ind in population if ind.valid]

    # If not enough valid, fill with random valid
    while len(population) < POPULATION_SIZE:
        ind = create_random_individual(generation)
        ind.evaluate(ml_model, population)
        if ind.valid:
            population.append(ind)

    return population[:POPULATION_SIZE]


def run_ga(ml_model=None, seed: int = 0, callback: Callable = None,
           output_dir: str = "logs") -> Tuple[Individual, List[Dict]]:
    """
    Run Genetic Algorithm to evolve maps.
    Returns (best_individual, generation_logs).
    Also writes ga_log.csv to output_dir.
    """
    random.seed(seed)
    np.random.seed(seed)

    population = initialize_population(0, ml_model)
    logs = []
    best_overall = max(population, key=lambda ind: ind.fitness)
    no_improvement = 0

    # Ensure output directory exists
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    log_file = Path(output_dir) / "ga_log.csv"

    # Open CSV for writing
    csv_fields = ['generation', 'best_fitness', 'mean_fitness', 'diversity',
                  'best_rule', 'best_ml', 'best_div', 'valid_count']
    with open(log_file, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=csv_fields)
        writer.writeheader()

    for gen in range(1, MAX_GENERATIONS + 1):
        # Sort by fitness
        population.sort(key=lambda ind: ind.fitness, reverse=True)

        # Track best
        current_best = population[0]
        if current_best.fitness > best_overall.fitness:
            best_overall = copy.deepcopy(current_best)
            no_improvement = 0
        else:
            no_improvement += 1

        # Log generation
        fitnesses = [ind.fitness for ind in population]
        log = {
            'generation': gen,
            'best_fitness': current_best.fitness,
            'mean_fitness': np.mean(fitnesses),
            'diversity': np.mean([ind.diversity for ind in population]),
            'best_rule': current_best.rule_score,
            'best_ml': current_best.ml_quality,
            'best_div': current_best.diversity,
            'valid_count': sum(1 for ind in population if ind.valid),
        }
        logs.append(log)

        # Write to CSV
        with open(log_file, 'a', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=csv_fields)
            writer.writerow(log)

        if callback:
            callback(gen, current_best, log)

        # Anti-exploit: re-simulate top 5 with real bot every 10 generations
        if gen % REVALIDATE_EVERY == 0:
            top_k = population[:REVALIDATE_TOP_K]
            _revalidate_top_individuals(top_k, seed + gen, ml_model)

        # Check termination (after anti-exploit so last gen gets revalidated if needed)
        if no_improvement >= NO_IMPROVEMENT_LIMIT:
            break

        # Create next generation
        new_population = []

        # Elitism: keep best individuals
        for i in range(ELITISM):
            elite = copy.deepcopy(population[i])
            elite.generation = gen
            new_population.append(elite)

        # Generate offspring
        while len(new_population) < POPULATION_SIZE:
            parent1 = tournament_selection(population)
            parent2 = tournament_selection(population)

            if random.random() < CROSSOVER_PROB:
                child1, child2 = crossover(parent1, parent2)
            else:
                child1, child2 = copy.deepcopy(parent1), copy.deepcopy(parent2)

            child1 = mutate(child1)
            child2 = mutate(child2)

            child1.generation = gen
            child2.generation = gen

            new_population.append(child1)
            if len(new_population) < POPULATION_SIZE:
                new_population.append(child2)

        # Evaluate new population
        for ind in new_population:
            ind.evaluate(ml_model, new_population)

        # Filter valid
        new_population = [ind for ind in new_population if ind.valid]

        # Fill if needed
        while len(new_population) < POPULATION_SIZE:
            ind = create_random_individual(gen)
            ind.evaluate(ml_model, new_population)
            if ind.valid:
                new_population.append(ind)

        population = new_population[:POPULATION_SIZE]

    return best_overall, logs


def _revalidate_top_individuals(top_individuals: List[Individual],
                                 base_seed: int, ml_model=None) -> None:
    """
    Anti-exploit guard: re-simulate top individuals with bot playtester.
    Updates their ml_quality based on actual game results.
    """
    if run_bot_game is None:
        return  # Bot module not available

    for i, ind in enumerate(top_individuals):
        # Use different strategy/skill for each to get diverse evaluation
        strategy = STRATEGIES[i % len(STRATEGIES)]
        skill = SKILLS[i % len(SKILLS)]
        run_seed = base_seed + i

        try:
            result = run_bot_game(ind.grid, strategy, skill, run_seed, None)
            # Compute quality from result: higher survival = better quality
            waves_survived = result.get('waves_survived', 0)
            victory = result.get('victory', False)

            # Quality: normalize waves survived (0-15) + bonus for victory
            quality = waves_survived / 15.0
            if victory:
                quality = min(1.0, quality + 0.2)

            # Update ML quality with actual result (blend with predicted)
            if ml_model is not None:
                try:
                    features_arr = np.array([ind.features[name] for name in FEATURE_NAMES]).reshape(1, -1)
                    pred = ml_model.predict(features_arr)[0]
                    pred = float(np.clip(pred, 0.0, 1.0))
                    # Blend: 70% actual, 30% predicted
                    ind.ml_quality = 0.7 * quality + 0.3 * pred
                except Exception:
                    ind.ml_quality = quality
            else:
                ind.ml_quality = quality

            # Recompute fitness with updated ml_quality
            ind.fitness = (W_RULE * ind.rule_score +
                           W_ML * ind.ml_quality +
                           W_DIVERSITY * ind.diversity)
        except Exception:
            # If bot fails, keep original ml_quality
            pass


def grid_to_array(grid: Grid) -> np.ndarray:
    """Convert grid to 12x20 numpy array for storage."""
    return grid.data.copy()


def array_to_grid(arr: np.ndarray) -> Grid:
    """Convert 12x20 numpy array to Grid."""
    return Grid(arr.astype(np.uint8))