"""
ML package.
Bot playtester, data generation, map quality model, difficulty director.
"""

from ml.bot import (BotStrategy, GreedyStrategy, SpreadStrategy, RandomStrategy,
                     BotSkill, BotPlayer, run_bot_game, STRATEGIES, SKILLS,
                     get_strategy_class)
from ml.datagen import (generate_dataset, load_dataset, simulate_map,
                         MapRecord, WaveRecord, RunRecord,
                         deduplicate_maps, drop_identical_result_maps)
from ml.train_map import (train_map_model, load_map_model, predict_map_quality,
                           predict_single, MODEL_PATH, FEATURES)
from ml.train_director import (train_director, load_director_model,
                                director_predict_proba, director_get_multipliers,
                                create_director_fn, rule_based_director,
                                DIRECTOR_MODEL_PATH, DIRECTOR_FEATURES)

__all__ = [
    'BotStrategy', 'GreedyStrategy', 'SpreadStrategy', 'RandomStrategy',
    'BotSkill', 'BotPlayer', 'run_bot_game', 'STRATEGIES', 'SKILLS', 'get_strategy_class',
    'generate_dataset', 'load_dataset', 'simulate_map',
    'MapRecord', 'WaveRecord', 'RunRecord',
    'deduplicate_maps', 'drop_identical_result_maps',
    'train_map_model', 'load_map_model', 'predict_map_quality', 'predict_single',
    'MODEL_PATH', 'FEATURES',
    'train_director', 'load_director_model', 'director_predict_proba',
    'director_get_multipliers', 'create_director_fn', 'rule_based_director',
    'DIRECTOR_MODEL_PATH', 'DIRECTOR_FEATURES',
]