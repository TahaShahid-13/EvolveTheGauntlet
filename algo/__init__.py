"""
Algorithms package.
BFS, A*, Heap, Features, Genetic Algorithm.
"""

from algo.bfs import bfs_path, is_valid_map, bfs_distance, reachable_tiles
from algo.heap import MinHeap
from algo.astar import astar_path, astar_path_length, manhattan
from algo.features import compute_features, compute_features_array, features_to_array, FEATURE_NAMES
from algo.ga import run_ga, Individual, create_random_individual, POPULATION_SIZE, MAX_GENERATIONS

__all__ = [
    'bfs_path', 'is_valid_map', 'bfs_distance', 'reachable_tiles',
    'MinHeap',
    'astar_path', 'astar_path_length', 'manhattan',
    'compute_features', 'compute_features_array', 'features_to_array', 'FEATURE_NAMES',
    'run_ga', 'Individual', 'create_random_individual', 'POPULATION_SIZE', 'MAX_GENERATIONS',
]