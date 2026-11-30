"""
Optimized Difficulty Director Training.
HistGradientBoostingClassifier: faster than LogisticRegression with CV, handles class imbalance natively.
3-fold GroupKFold instead of 5. No scaler needed.
"""

from typing import Dict, Tuple, Optional, List, Any
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.dummy import DummyClassifier

from ml.datagen import load_dataset


DIRECTOR_MODEL_PATH = "ml/models/director_fast.joblib"
DIRECTOR_FEATURES = [
    'hp_lost_last', 'leaked_last', 'avg_ttk', 'unspent_coins',
    'tower_count', 'tower_value', 'share_archer', 'share_cannon',
    'share_mage', 'share_slow', 'wave_no', 'map_quality'
]
TARGET_COL = 'struggled_next'
GROUP_COL = 'map_id'
ADJUST_FACTOR_COL = 'adjust_factor'


def prepare_director_data(waves_df: pd.DataFrame, runs_df: pd.DataFrame,
                          hp_threshold: float = 0.10) -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Prepare training data for director."""
    df = waves_df[waves_df[ADJUST_FACTOR_COL] == 1.0].copy()
    print(f"Rows with adjust_factor=1.0: {len(df)}")

    df = df.sort_values(['map_id', 'bot_strategy', 'bot_skill', 'wave_no'])

    df['hp_lost_next'] = df.groupby(['map_id', 'bot_strategy', 'bot_skill'])['hp_lost_last'].shift(-1)
    df['wave_no_next'] = df.groupby(['map_id', 'bot_strategy', 'bot_skill'])['wave_no'].shift(-1)

    MAX_HP = 100
    df['struggled_next'] = (df['hp_lost_next'] > hp_threshold * MAX_HP).astype(int)

    df = df.dropna(subset=['hp_lost_next', 'struggled_next'])

    X = df[DIRECTOR_FEATURES].copy()
    y = df[TARGET_COL].copy()
    groups = df[GROUP_COL].copy()

    X = X.fillna(X.median())

    pos_rate = y.mean()
    print(f"Positive class rate: {pos_rate:.3f} ({y.sum()}/{len(y)})")
    if pos_rate < 0.15 or pos_rate > 0.85:
        print(f"  WARNING: Class imbalance (target 0.25-0.45)")

    return X, y, groups


def create_director_models(random_state: int = 42) -> Dict[str, Any]:
    """Create director models - HistGradientBoostingClassifier is fast and handles imbalance."""
    return {
        'hist_gradient_boosting': HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=6,
            min_samples_leaf=10,
            learning_rate=0.1,
            l2_regularization=0.1,
            class_weight='balanced',
            random_state=random_state,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
        ),
        'decision_tree': DecisionTreeClassifier(
            random_state=random_state,
            max_depth=5,
            min_samples_leaf=10,
            class_weight='balanced'
        ),
        'majority_class': DummyClassifier(strategy='most_frequent'),
    }


def rule_based_director(features: Dict) -> Dict[str, float]:
    """Rule-based director (baseline + permanent fallback)."""
    hp_lost = features.get('hp_lost_last', 0)
    leaked = features.get('leaked_last', 0)
    wave_no = features.get('wave_no', 1)

    health_mult = 1.0
    speed_mult = 1.0
    count_mult = 1.0

    if hp_lost > 15 or leaked > 2:
        health_mult = 1.15
        speed_mult = 1.05
        count_mult = 1.1
    elif hp_lost == 0 and leaked == 0:
        health_mult = 0.9
        speed_mult = 0.95
        count_mult = 0.95

    wave_factor = 1.0 + 0.02 * (wave_no - 1)
    health_mult *= wave_factor

    return {
        'health_mult': np.clip(health_mult, 0.7, 1.3),
        'speed_mult': np.clip(speed_mult, 0.9, 1.1),
        'count_mult': np.clip(count_mult, 0.7, 1.3),
    }


def evaluate_director_model(model: Any, X: pd.DataFrame, y: pd.Series,
                            groups: pd.Series, cv: int = 3) -> Dict:
    """Evaluate director model with GroupKFold CV (3 folds)."""
    cv_splitter = GroupKFold(n_splits=cv)
    y_pred = cross_val_predict(model, X, y, groups=groups, cv=cv_splitter)

    return {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
    }


def train_director_fast(data_dir: str = "data", model_path: str = DIRECTOR_MODEL_PATH,
                        hp_threshold: float = 0.10, random_state: int = 42) -> Dict:
    """Train optimized difficulty director."""
    print("Loading dataset...")
    maps_df, waves_df, runs_df = load_dataset(data_dir)

    print("Preparing director training data...")
    X, y, groups = prepare_director_data(waves_df, runs_df, hp_threshold)

    print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")

    models = create_director_models(random_state)
    results = {}

    print("\nEvaluating models with GroupKFold CV (3-fold)...")
    for name, model in models.items():
        print(f"\n  {name}...")
        metrics = evaluate_director_model(model, X, y, groups, cv=3)
        results[name] = metrics
        print(f"    Accuracy: {metrics['accuracy']:.4f}")
        print(f"    Precision: {metrics['precision']:.4f}")
        print(f"    Recall: {metrics['recall']:.4f}")
        print(f"    F1: {metrics['f1']:.4f}")
        print(f"    Confusion Matrix: {metrics['confusion_matrix']}")

    # Train final models on full data
    print("\nTraining final models on full dataset...")
    final_models = {}

    for name, model in models.items():
        model.fit(X, y)
        final_models[name] = model

    # Save best model (HistGradientBoosting)
    best_model = final_models['hist_gradient_boosting']

    model_data = {
        'model': best_model,
        'all_models': final_models,
        'features': DIRECTOR_FEATURES,
        'target': TARGET_COL,
        'threshold': hp_threshold,
        'metrics': results,
        'rule_baseline_fn': rule_based_director,
    }

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_data, model_path)
    print(f"\nDirector model saved to {model_path}")

    return model_data


def load_director_model(model_path: str = DIRECTOR_MODEL_PATH) -> Optional[Dict]:
    """Load director model defensively."""
    try:
        return joblib.load(model_path)
    except Exception:
        return None


def director_predict_proba(model_dict: Dict, features: Dict) -> float:
    """Get probability of struggled_next from director model."""
    if model_dict is None:
        return 0.5

    model = model_dict['model']
    feature_names = model_dict['features']

    X = np.array([[features.get(f, 0) for f in feature_names]])
    proba = model.predict_proba(X)[0]
    return float(proba[1]) if len(proba) > 1 else 0.5


if __name__ == "__main__":
    train_director_fast()