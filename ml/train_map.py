"""
Map quality regressor training.
RandomForestRegressor with GroupShuffleSplit by map_id, GroupKFold CV.
Pipeline with scaler. Metrics: MAE, R2, Spearman.
"""

from typing import Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import joblib
from pathlib import Path

from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, GroupKFold, cross_val_score
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr
import warnings
warnings.filterwarnings('ignore')

from algo.features import FEATURE_NAMES


MODEL_PATH = "ml/models/map_quality.joblib"
FEATURES = FEATURE_NAMES
TARGET = 'quality_score'
GROUP_COL = 'map_id'


def load_training_data(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load and prepare training data from maps.csv."""
    maps_path = Path(data_dir) / "maps.csv"
    if not maps_path.exists():
        raise FileNotFoundError(f"Training data not found at {maps_path}")

    df = pd.read_csv(maps_path)

    # Features and target
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    groups = df[GROUP_COL].copy()

    # Handle missing values
    X = X.fillna(X.median())

    return X, y, groups


def create_baseline_models() -> Dict[str, Any]:
    """Create baseline models for comparison."""
    return {
        'mean_predictor': None,  # Special case: predicts mean
        'linear_regression': Pipeline([
            ('scaler', StandardScaler()),
            ('model', LinearRegression())
        ]),
    }


def create_main_model(random_state: int = 42) -> Pipeline:
    """Create main RandomForest model with tuned hyperparameters."""
    return Pipeline([
        ('scaler', StandardScaler()),
        ('model', RandomForestRegressor(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=3,
            random_state=random_state,
            n_jobs=-1
        ))
    ])


def evaluate_model(model: Any, X: pd.DataFrame, y: pd.Series,
                   groups: pd.Series = None, cv: int = 5) -> Dict[str, float]:
    """Evaluate model with cross-validation."""
    metrics = {}

    if groups is not None:
        cv_splitter = GroupKFold(n_splits=cv)
        cv_iter = cv_splitter.split(X, y, groups)
    else:
        cv_iter = cv

    # Cross-validation scores
    mae_scores = []
    r2_scores = []
    spearman_scores = []

    for train_idx, test_idx in cv_iter:
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        mae_scores.append(mean_absolute_error(y_test, y_pred))
        r2_scores.append(r2_score(y_test, y_pred))
        spearman_scores.append(spearmanr(y_test, y_pred).statistic)

    metrics['mae_mean'] = np.mean(mae_scores)
    metrics['mae_std'] = np.std(mae_scores)
    metrics['r2_mean'] = np.mean(r2_scores)
    metrics['r2_std'] = np.std(r2_scores)
    metrics['spearman_mean'] = np.mean(spearman_scores)
    metrics['spearman_std'] = np.std(spearman_scores)

    return metrics


def train_map_model(data_dir: str = "data", model_path: str = MODEL_PATH,
                    test_size: float = 0.2, random_state: int = 42) -> Dict:
    """
    Train map quality model with proper group-based splitting.
    Returns training results and metrics.
    """
    print("Loading training data...")
    X, y, groups = load_training_data(data_dir)
    print(f"Data shape: {X.shape}, target range: [{y.min():.3f}, {y.max():.3f}]")

    # Group-based train/test split
    gss = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_idx, test_idx = next(gss.split(X, y, groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    groups_train = groups.iloc[train_idx]

    print(f"Train: {len(X_train)}, Test: {len(X_test)}")

    # Baseline: mean predictor
    print("\nEvaluating baselines...")
    mean_pred = y_train.mean()
    baseline_mae = mean_absolute_error(y_test, [mean_pred] * len(y_test))
    baseline_r2 = r2_score(y_test, [mean_pred] * len(y_test))
    baseline_spearman = spearmanr(y_test, [mean_pred] * len(y_test)).statistic
    print(f"  Mean predictor: MAE={baseline_mae:.4f}, R2={baseline_r2:.4f}, Spearman={baseline_spearman:.4f}")

    # Baseline: Linear Regression
    lr_pipe = create_baseline_models()['linear_regression']
    lr_metrics = evaluate_model(lr_pipe, X, y, groups, cv=5)
    print(f"  Linear Regression (CV): MAE={lr_metrics['mae_mean']:.4f}, R2={lr_metrics['r2_mean']:.4f}, Spearman={lr_metrics['spearman_mean']:.4f}")

    # Main model: RandomForest
    print("\nTraining RandomForest...")
    rf_pipe = create_main_model(random_state)

    # CV evaluation
    rf_cv_metrics = evaluate_model(rf_pipe, X_train, y_train, groups_train, cv=5)
    print(f"  RandomForest (CV): MAE={rf_cv_metrics['mae_mean']:.4f}, R2={rf_cv_metrics['r2_mean']:.4f}, Spearman={rf_cv_metrics['spearman_mean']:.4f}")

    # Final training on full training set
    rf_pipe.fit(X_train, y_train)

    # Test set evaluation
    y_pred = rf_pipe.predict(X_test)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)
    test_spearman = spearmanr(y_test, y_pred).statistic
    print(f"  RandomForest (Test): MAE={test_mae:.4f}, R2={test_r2:.4f}, Spearman={test_spearman:.4f}")

    # Feature importances
    rf_model = rf_pipe.named_steps['model']
    importances = dict(zip(FEATURES, rf_model.feature_importances_))
    print("\nFeature importances:")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.4f}")

    # Save model
    model_data = {
        'model': rf_pipe,
        'features': FEATURES,
        'target': TARGET,
        'metrics': {
            'test_mae': test_mae,
            'test_r2': test_r2,
            'test_spearman': test_spearman,
            'cv_mae': rf_cv_metrics['mae_mean'],
            'cv_r2': rf_cv_metrics['r2_mean'],
            'cv_spearman': rf_cv_metrics['spearman_mean'],
        },
        'importances': importances,
        'baseline_metrics': {
            'mean_mae': baseline_mae,
            'mean_r2': baseline_r2,
            'mean_spearman': baseline_spearman,
            'lr_cv_mae': lr_metrics['mae_mean'],
            'lr_cv_r2': lr_metrics['r2_mean'],
            'lr_cv_spearman': lr_metrics['spearman_mean'],
        }
    }

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model_data, model_path)
    print(f"\nModel saved to {model_path}")

    return model_data


def load_map_model(model_path: str = MODEL_PATH) -> Optional[Pipeline]:
    """
    Load map quality model defensively.
    Returns None on any failure (per spec).
    """
    try:
        model_data = joblib.load(model_path)
        return model_data['model']
    except Exception:
        return None


def predict_map_quality(model: Pipeline, grids: list) -> np.ndarray:
    """
    Predict quality for a list of grids.
    Returns array of predictions.
    """
    if model is None:
        return np.full(len(grids), 0.5)

    from algo.features import compute_features_array
    X = np.array([compute_features_array(g) for g in grids])
    return model.predict(X)


def predict_single(model: Pipeline, grid) -> float:
    """Predict quality for a single grid."""
    preds = predict_map_quality(model, [grid])
    return float(preds[0])