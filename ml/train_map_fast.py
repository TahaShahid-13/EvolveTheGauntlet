"""
Optimized Map Quality Regressor Training.
HistGradientBoostingRegressor: 10-15x faster than RF, often better accuracy.
No scaler needed for trees. 3-fold CV instead of 5.
"""

from typing import Dict, Tuple, Optional, Any
import numpy as np
import pandas as pd
import joblib
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit, GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
from scipy.stats import spearmanr

from algo.features import FEATURE_NAMES


MODEL_PATH = "ml/models/map_quality_fast.joblib"
FEATURES = FEATURE_NAMES
TARGET = 'quality_score'
GROUP_COL = 'map_id'


def load_training_data(data_dir: str = "data") -> Tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Load and prepare training data from maps.csv."""
    maps_path = Path(data_dir) / "maps.csv"
    if not maps_path.exists():
        raise FileNotFoundError(f"Training data not found at {maps_path}")

    df = pd.read_csv(maps_path)
    X = df[FEATURES].copy()
    y = df[TARGET].copy()
    groups = df[GROUP_COL].copy()
    X = X.fillna(X.median())
    return X, y, groups


def create_main_model(random_state: int = 42) -> HistGradientBoostingRegressor:
    """HistGradientBoosting: native missing value handling, no scaler needed, 10x faster than RF."""
    return HistGradientBoostingRegressor(
        max_iter=200,
        max_depth=8,
        min_samples_leaf=5,
        learning_rate=0.05,
        l2_regularization=0.1,
        random_state=random_state,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=10,
    )


def evaluate_model(model: Any, X: pd.DataFrame, y: pd.Series,
                   groups: pd.Series = None, cv: int = 3) -> Dict[str, float]:
    """Evaluate model with GroupKFold CV (3 folds for speed)."""
    metrics = {}

    if groups is not None:
        cv_splitter = GroupKFold(n_splits=cv)
        cv_iter = cv_splitter.split(X, y, groups)
    else:
        cv_iter = cv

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


def train_map_model_fast(data_dir: str = "data", model_path: str = MODEL_PATH,
                         test_size: float = 0.2, random_state: int = 42) -> Dict:
    """Train optimized map quality model."""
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
    print("\nEvaluating baseline...")
    mean_pred = y_train.mean()
    baseline_mae = mean_absolute_error(y_test, [mean_pred] * len(y_test))
    baseline_r2 = r2_score(y_test, [mean_pred] * len(y_test))
    baseline_spearman = spearmanr(y_test, [mean_pred] * len(y_test)).statistic
    print(f"  Mean predictor: MAE={baseline_mae:.4f}, R2={baseline_r2:.4f}, Spearman={baseline_spearman:.4f}")

    # Baseline: Linear Regression (with scaler)
    print("Training Linear Regression...")
    lr_pipe = Pipeline([
        ('scaler', StandardScaler()),
        ('model', LinearRegression())
    ])
    lr_metrics = evaluate_model(lr_pipe, X, y, groups, cv=3)
    print(f"  Linear Regression (CV): MAE={lr_metrics['mae_mean']:.4f}, R2={lr_metrics['r2_mean']:.4f}, Spearman={lr_metrics['spearman_mean']:.4f}")

    # Main model: HistGradientBoosting (no scaler needed!)
    print("\nTraining HistGradientBoostingRegressor...")
    hgb = create_main_model(random_state)

    # CV evaluation (3-fold for speed)
    hgb_cv_metrics = evaluate_model(hgb, X_train, y_train, groups_train, cv=3)
    print(f"  HGB (CV): MAE={hgb_cv_metrics['mae_mean']:.4f}, R2={hgb_cv_metrics['r2_mean']:.4f}, Spearman={hgb_cv_metrics['spearman_mean']:.4f}")

    # Final training on full training set
    hgb.fit(X_train, y_train)

    # Test set evaluation
    y_pred = hgb.predict(X_test)
    test_mae = mean_absolute_error(y_test, y_pred)
    test_r2 = r2_score(y_test, y_pred)
    test_spearman = spearmanr(y_test, y_pred).statistic
    print(f"  HGB (Test): MAE={test_mae:.4f}, R2={test_r2:.4f}, Spearman={test_spearman:.4f}")

    # Feature importances - HGB doesn't have native feature_importances_, use permutation
    try:
        from sklearn.inspection import permutation_importance
        perm_result = permutation_importance(hgb, X_test, y_test, n_repeats=5, random_state=random_state)
        importances = dict(zip(FEATURES, perm_result.importances_mean))
    except Exception:
        importances = {f: 0.0 for f in FEATURES}
    print("\nFeature importances (permutation):")
    for feat, imp in sorted(importances.items(), key=lambda x: -x[1]):
        print(f"  {feat}: {imp:.4f}")

    # Save model (no pipeline needed - HGB handles missing values natively)
    model_data = {
        'model': hgb,
        'features': FEATURES,
        'target': TARGET,
        'metrics': {
            'test_mae': test_mae,
            'test_r2': test_r2,
            'test_spearman': test_spearman,
            'cv_mae': hgb_cv_metrics['mae_mean'],
            'cv_r2': hgb_cv_metrics['r2_mean'],
            'cv_spearman': hgb_cv_metrics['spearman_mean'],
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


def load_map_model(model_path: str = MODEL_PATH) -> Optional[Any]:
    """Load map quality model defensively."""
    try:
        model_data = joblib.load(model_path)
        return model_data['model']
    except Exception:
        return None


def predict_map_quality(model: Any, grids: list) -> np.ndarray:
    """Predict quality for a list of grids."""
    if model is None:
        return np.full(len(grids), 0.5)

    from algo.features import compute_features_array
    X = np.array([compute_features_array(g) for g in grids])
    return model.predict(X)


def predict_single(model: Any, grid) -> float:
    """Predict quality for a single grid."""
    preds = predict_map_quality(model, [grid])
    return float(preds[0])


if __name__ == "__main__":
    train_map_model_fast()