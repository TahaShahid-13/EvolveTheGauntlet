"""
Difficulty Director training.
Logistic Regression (main), Decision Tree, rule-based baseline, majority-class.
Features: past only, no leakage. Train ONLY on rows with adjust_factor = 1.0.
Label: struggled_next = 1 if base loses > threshold share of max HP in next wave.
"""

from typing import Dict, Tuple, Optional, List, Any
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
from sklearn.dummy import DummyClassifier

from ml.datagen import load_dataset


DIRECTOR_MODEL_PATH = "ml/models/director.joblib"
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
    """
    Prepare training data for director.
    Label: struggled_next = 1 if base loses more than threshold share of max HP in next wave.
    Only use rows with adjust_factor = 1.0 (director off).
    """
    # Filter to adjust_factor = 1.0 (director off)
    df = waves_df[waves_df[ADJUST_FACTOR_COL] == 1.0].copy()
    print(f"Rows with adjust_factor=1.0: {len(df)}")

    # Need to compute struggled_next from NEXT wave's hp_lost
    # For each game (map_id + strategy + skill), look at next wave
    df = df.sort_values(['map_id', 'bot_strategy', 'bot_skill', 'wave_no'])

    # Compute next wave hp_lost for each row
    df['hp_lost_next'] = df.groupby(['map_id', 'bot_strategy', 'bot_skill'])['hp_lost_last'].shift(-1)
    df['wave_no_next'] = df.groupby(['map_id', 'bot_strategy', 'bot_skill'])['wave_no'].shift(-1)

    # Max HP is 100 (START_HP)
    MAX_HP = 100
    df['struggled_next'] = (df['hp_lost_next'] > hp_threshold * MAX_HP).astype(int)

    # Drop last wave of each game (no next wave)
    df = df.dropna(subset=['hp_lost_next', 'struggled_next'])

    # Features and target
    X = df[DIRECTOR_FEATURES].copy()
    y = df[TARGET_COL].copy()
    groups = df[GROUP_COL].copy()

    # Handle missing values
    X = X.fillna(X.median())

    # Check class balance
    pos_rate = y.mean()
    print(f"Positive class rate: {pos_rate:.3f} ({y.sum()}/{len(y)})")
    if pos_rate < 0.15 or pos_rate > 0.85:
        print(f"  WARNING: Class imbalance (target 0.25-0.45)")

    return X, y, groups


def create_director_models(random_state: int = 42) -> Dict[str, Any]:
    """Create director models."""
    return {
        'logistic_regression': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LogisticRegression(
                random_state=random_state,
                max_iter=1000,
                class_weight='balanced'
            ))
        ]),
        'decision_tree': DecisionTreeClassifier(
            random_state=random_state,
            max_depth=5,
            min_samples_leaf=10,
            class_weight='balanced'
        ),
        'rule_baseline': None,  # Special: rule-based director
        'majority_class': DummyClassifier(strategy='most_frequent'),
    }


def rule_based_director(features: Dict) -> Dict[str, float]:
    """
    Rule-based director (baseline + permanent fallback).
    If hp_lost_last > 15 or leaked_last > 2: increase difficulty.
    If hp_lost_last == 0 and leaked_last == 0: decrease difficulty.
    """
    hp_lost = features.get('hp_lost_last', 0)
    leaked = features.get('leaked_last', 0)
    wave_no = features.get('wave_no', 1)

    # Base multipliers
    health_mult = 1.0
    speed_mult = 1.0
    count_mult = 1.0

    if hp_lost > 15 or leaked > 2:
        # Player struggling - increase difficulty
        health_mult = 1.15
        speed_mult = 1.05
        count_mult = 1.1
    elif hp_lost == 0 and leaked == 0:
        # Player dominating - decrease difficulty
        health_mult = 0.9
        speed_mult = 0.95
        count_mult = 0.95

    # Wave scaling
    wave_factor = 1.0 + 0.02 * (wave_no - 1)
    health_mult *= wave_factor

    return {
        'health_mult': np.clip(health_mult, 0.7, 1.3),
        'speed_mult': np.clip(speed_mult, 0.9, 1.1),
        'count_mult': np.clip(count_mult, 0.7, 1.3),
    }


def evaluate_director_model(model: Any, X: pd.DataFrame, y: pd.Series,
                            groups: pd.Series, cv: int = 5) -> Dict:
    """Evaluate director model with group-based CV."""
    cv_splitter = GroupKFold(n_splits=cv)
    y_pred = cross_val_predict(model, X, y, groups=groups, cv=cv_splitter)

    return {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y, y_pred).tolist(),
    }


def train_director(data_dir: str = "data", model_path: str = DIRECTOR_MODEL_PATH,
                   hp_threshold: float = 0.10, random_state: int = 42) -> Dict:
    """Train difficulty director models."""
    print("Loading dataset...")
    maps_df, waves_df, runs_df = load_dataset(data_dir)

    print("Preparing director training data...")
    X, y, groups = prepare_director_data(waves_df, runs_df, hp_threshold)

    print(f"Training data: {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Class distribution: {y.value_counts().to_dict()}")

    models = create_director_models(random_state)
    results = {}

    print("\nEvaluating models with GroupKFold CV...")
    for name, model in models.items():
        if name == 'rule_baseline':
            # Rule-based doesn't need CV - it's deterministic
            # We'll evaluate it on test predictions
            continue

        print(f"\n  {name}...")
        metrics = evaluate_director_model(model, X, y, groups, cv=5)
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
        if name == 'rule_baseline':
            continue
        model.fit(X, y)
        final_models[name] = model

    # Evaluate rule-based on same data (using predictions)
    rule_preds = []
    for _, row in X.iterrows():
        features = row.to_dict()
        rule_out = rule_based_director(features)
        # Rule-based doesn't directly predict struggled_next
        # We'll skip direct comparison for now

    # Save best model (Logistic Regression)
    best_model = final_models['logistic_regression']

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
    """
    Get probability of struggled_next from director model.
    Returns p in [0, 1].
    """
    if model_dict is None:
        return 0.5

    model = model_dict['model']
    feature_names = model_dict['features']

    X = np.array([[features.get(f, 0) for f in feature_names]])
    try:
        proba = model.predict_proba(X)[0, 1]
        return float(proba)
    except Exception:
        return 0.5


def director_get_multipliers(model_dict: Dict, features: Dict, p_target: float = 0.35) -> Dict[str, float]:
    """
    Convert director probability to difficulty multipliers.
    Mapping with p* = 0.35:
    health_mult = size_mult = clip(1 + 0.8*(p* - p), 0.7, 1.3)
    speed_mult = clip(1 + 0.3*(p* - p), 0.9, 1.1)
    """
    if model_dict is None:
        return {'health_mult': 1.0, 'speed_mult': 1.0, 'count_mult': 1.0}

    p = director_predict_proba(model_dict, features)

    health_mult = np.clip(1.0 + 0.8 * (p_target - p), 0.7, 1.3)
    speed_mult = np.clip(1.0 + 0.3 * (p_target - p), 0.9, 1.1)
    count_mult = health_mult  # size_mult = health_mult per spec

    return {
        'health_mult': float(health_mult),
        'speed_mult': float(speed_mult),
        'count_mult': float(count_mult),
    }


def create_director_fn(model_dict: Dict, p_target: float = 0.35) -> callable:
    """Create director function for use in simulation."""
    def director(features: Dict) -> Dict[str, float]:
        return director_get_multipliers(model_dict, features, p_target)
    return director