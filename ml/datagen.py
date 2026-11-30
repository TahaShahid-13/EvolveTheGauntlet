"""
Data generation for training ML models.
Runs bot playtests across maps, strategies, skills.
Outputs: maps.csv, waves.csv, runs.csv
Multiprocessing for parallel generation.
"""

from typing import List, Dict, Tuple, Optional
import numpy as np
import pandas as pd
import random
import hashlib
from pathlib import Path
from multiprocessing import Pool, cpu_count
from dataclasses import dataclass, asdict

from core.grid import Grid, GRID_W, GRID_H
from core.sim import create_simulation, Simulation
from algo.features import compute_features, FEATURE_NAMES
from ml.bot import run_bot_game, STRATEGIES, SKILLS


def stable_hash(*args) -> int:
    """
    Stable hash function that produces consistent results across Python runs.
    Uses MD5 for deterministic hashing.
    """
    # Convert args to string and hash
    s = '|'.join(str(a) for a in args)
    return int(hashlib.md5(s.encode()).hexdigest(), 16) % (2**32)


def _worker_init(seed: int):
    """Initialize worker process with deterministic seed."""
    random.seed(seed)
    np.random.seed(seed)


@dataclass
class MapRecord:
    map_id: str
    seed: int
    grid_w: int
    grid_h: int
    route_length: float
    num_turns: float
    straightness: float
    buildable_near_route: float
    choke_points: float
    dead_ends: float
    coverage: float
    blocked_ratio: float
    quality_score: float


@dataclass
class WaveRecord:
    game_id: str
    map_id: str
    bot_strategy: str
    bot_skill: str
    adjust_factor: float
    hp_lost_last: float
    leaked_last: float
    avg_ttk: float
    unspent_coins: float
    tower_count: float
    tower_value: float
    share_archer: float
    share_cannon: float
    share_mage: float
    share_slow: float
    wave_no: int
    map_quality: float
    struggled_next: int


@dataclass
class RunRecord:
    run_id: str
    map_id: str
    strategy: str
    skill: str
    seed: int
    enemies_total: int
    enemies_leaked: int
    final_hp: int
    waves_survived: int
    sim_seconds: float
    adjust_factor: float


def grid_hash(grid: Grid) -> str:
    """Unique hash for grid deduplication."""
    return hashlib.md5(grid.data.tobytes()).hexdigest()[:16]


def compute_map_quality(run_records: List[RunRecord], target_leak_rate: float = 0.15) -> float:
    """
    Compute map quality label from multiple runs.
    L = average leak rate across all runs.
    Quality = 1 - |L - Lt| / max(Lt, 1-Lt) with optional std penalty.
    """
    if not run_records:
        return 0.5

    leak_rates = []
    for r in run_records:
        if r.enemies_total > 0:
            leak_rates.append(r.enemies_leaked / r.enemies_total)

    if not leak_rates:
        return 0.5

    L = np.mean(leak_rates)
    Lt = target_leak_rate

    if L <= Lt:
        quality = 1.0 - (Lt - L) / Lt
    else:
        quality = 1.0 - (L - Lt) / (1.0 - Lt)

    # Optional: subtract 0.2 * std across strategies
    if len(leak_rates) > 1:
        quality -= 0.2 * np.std(leak_rates)

    return float(np.clip(quality, 0.0, 1.0))


def simulate_map(grid: Grid, map_id: str, seed: int = 0,
                 strategies: List[str] = None, skills: List[str] = None,
                 repeats: int = 3, director=None) -> Tuple[MapRecord, List[WaveRecord], List[RunRecord]]:
    """
    Simulate a single map with all strategy/skill combinations.
    Returns map record, wave records, and run records.
    """
    strategies = strategies or STRATEGIES
    skills = skills or SKILLS

    # Compute features
    features = compute_features(grid)

    # Run all combinations
    run_records = []
    wave_records = []
    game_id = 0

    for strategy in strategies:
        for skill in skills:
            for rep in range(repeats):
                run_seed = stable_hash(map_id, strategy, skill, rep, seed)
                result = run_bot_game(grid, strategy, skill, run_seed, director)

                # Run record
                run_id = f"{map_id}_{strategy}_{skill}_{rep}"
                run_rec = RunRecord(
                    run_id=run_id,
                    map_id=map_id,
                    strategy=strategy,
                    skill=skill,
                    seed=run_seed,
                    enemies_total=result['total_enemies_spawned'],
                    enemies_leaked=result['total_enemies_leaked'],
                    final_hp=result['final_hp'],
                    waves_survived=result['waves_survived'],
                    sim_seconds=result['sim_seconds'],
                    adjust_factor=result['adjust_factor'],
                )
                run_records.append(run_rec)

                # Wave records
                for wr in result['wave_results']:
                    wave_id = f"{run_id}_w{wr['wave_no']}"
                    wave_rec = WaveRecord(
                        game_id=wave_id,
                        map_id=map_id,
                        bot_strategy=strategy,
                        bot_skill=skill,
                        adjust_factor=result['adjust_factor'],
                        hp_lost_last=wr.get('hp_lost', 0),
                        leaked_last=wr.get('enemies_leaked', 0),
                        avg_ttk=wr.get('avg_ttk', 0),
                        unspent_coins=wr.get('unspent_coins', 0),
                        tower_count=wr.get('tower_count', 0),
                        tower_value=wr.get('tower_value', 0),
                        share_archer=wr.get('share_archer', 0),
                        share_cannon=wr.get('share_cannon', 0),
                        share_mage=wr.get('share_mage', 0),
                        share_slow=wr.get('share_slow', 0),
                        wave_no=wr['wave_no'],
                        map_quality=0.5,  # Will be updated after quality computed
                        struggled_next=0,  # Will be computed in director training
                    )
                    wave_records.append(wave_rec)

                game_id += 1

    # Compute map quality
    quality = compute_map_quality(run_records)

    # Update wave records with map quality
    for wr in wave_records:
        wr.map_quality = quality

    # Map record
    map_rec = MapRecord(
        map_id=map_id,
        seed=seed,
        grid_w=GRID_W,
        grid_h=GRID_H,
        route_length=features['route_length'],
        num_turns=features['num_turns'],
        straightness=features['straightness'],
        buildable_near_route=features['buildable_near_route'],
        choke_points=features['choke_points'],
        dead_ends=features['dead_ends'],
        coverage=features['coverage'],
        blocked_ratio=features['blocked_ratio'],
        quality_score=quality,
    )

    return map_rec, wave_records, run_records


def _simulate_map_wrapper(args: Tuple) -> Tuple[MapRecord, List[WaveRecord], List[RunRecord]]:
    """Wrapper for multiprocessing."""
    return simulate_map(*args)


def generate_dataset(num_maps: int = 3000, output_dir: str = "data",
                     strategies: List[str] = None, skills: List[str] = None,
                     repeats: int = 3, n_workers: int = None,
                     seed: int = 42) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Generate full dataset by simulating many maps.
    Returns (maps_df, waves_df, runs_df) and saves CSVs.
    """
    random.seed(seed)
    np.random.seed(seed)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    strategies = strategies or STRATEGIES
    skills = skills or SKILLS
    n_workers = n_workers or min(cpu_count(), 8)

    print(f"Generating {num_maps} maps with {n_workers} workers...")
    print(f"Strategies: {strategies}, Skills: {skills}, Repeats: {repeats}")

    # Generate unique maps
    maps_data = []
    seen_hashes = set()
    map_args = []

    while len(map_args) < num_maps:
        # Create random grid
        grid = Grid()
        data = grid.data.copy()
        blocked_prob = random.uniform(0.20, 0.35)
        mask = np.random.random((GRID_H, GRID_W)) < blocked_prob
        data[mask] = 1
        data[GRID_H//2, 0] = 0  # spawn (row 6, col 0)
        data[GRID_H//2, GRID_W-1] = 0  # base (row 6, col 19)
        grid = Grid(data)

        # Validate
        from algo.bfs import is_valid_map
        from algo.astar import astar_path
        if not is_valid_map(grid):
            continue

        path = astar_path(grid, (0, GRID_H//2), (GRID_W-1, GRID_H//2))
        if not path or len(path) < 20:
            continue

        # Check duplicate
        h = grid_hash(grid)
        if h in seen_hashes:
            continue

        seen_hashes.add(h)
        map_id = f"map_{len(map_args):06d}"
        map_args.append((grid, map_id, seed + len(map_args), strategies, skills, repeats, None))

    print(f"Generated {len(map_args)} unique valid maps")

    # Parallel simulation with deterministic worker seeding
    all_map_records = []
    all_wave_records = []
    all_run_records = []

    # Create worker seeds deterministically
    worker_seeds = [stable_hash(seed, 'worker', w) for w in range(n_workers)]

    with Pool(n_workers, initializer=_worker_init, initargs=(worker_seeds[0],)) as pool:
        for i, (map_rec, wave_recs, run_recs) in enumerate(pool.imap_unordered(_simulate_map_wrapper, map_args)):
            all_map_records.append(map_rec)
            all_wave_records.extend(wave_recs)
            all_run_records.extend(run_recs)

            if (i + 1) % 100 == 0:
                print(f"  Completed {i + 1}/{len(map_args)} maps")

    # Convert to DataFrames
    maps_df = pd.DataFrame([asdict(r) for r in all_map_records])
    waves_df = pd.DataFrame([asdict(r) for r in all_wave_records])
    runs_df = pd.DataFrame([asdict(r) for r in all_run_records])

    # Save CSVs
    maps_df.to_csv(output_path / "maps.csv", index=False)
    waves_df.to_csv(output_path / "waves.csv", index=False)
    runs_df.to_csv(output_path / "runs.csv", index=False)

    print(f"Saved: maps.csv ({len(maps_df)}), waves.csv ({len(waves_df)}), runs.csv ({len(runs_df)})")

    return maps_df, waves_df, runs_df


def load_dataset(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load existing dataset from CSVs."""
    path = Path(data_dir)
    maps_df = pd.read_csv(path / "maps.csv")
    waves_df = pd.read_csv(path / "waves.csv")
    runs_df = pd.read_csv(path / "runs.csv")
    return maps_df, waves_df, runs_df


def deduplicate_maps(maps_df: pd.DataFrame, waves_df: pd.DataFrame,
                     runs_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Remove duplicate maps by grid hash (would need hash column)."""
    # For now, deduplicate by map_id if somehow duplicated
    maps_df = maps_df.drop_duplicates(subset='map_id', keep='first')
    valid_ids = set(maps_df['map_id'])
    waves_df = waves_df[waves_df['map_id'].isin(valid_ids)]
    runs_df = runs_df[runs_df['map_id'].isin(valid_ids)]
    return maps_df, waves_df, runs_df


def drop_identical_result_maps(maps_df: pd.DataFrame, runs_df: pd.DataFrame,
                               waves_df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Drop maps whose runs all gave identical results (no variance)."""
    # Group runs by map_id, check if all runs have same (enemies_leaked, final_hp, waves_survived)
    run_keys = runs_df.groupby('map_id').apply(
        lambda g: g[['enemies_leaked', 'final_hp', 'waves_survived']].drop_duplicates().shape[0]
    )
    keep_maps = run_keys[run_keys > 1].index.tolist()

    maps_df = maps_df[maps_df['map_id'].isin(keep_maps)]
    waves_df = waves_df[waves_df['map_id'].isin(keep_maps)]
    runs_df = runs_df[runs_df['map_id'].isin(keep_maps)]

    return maps_df, waves_df, runs_df