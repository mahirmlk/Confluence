"""Bounded held-out partial dependence (PDP) and ICE curves for binary classifiers."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


MAX_SAMPLES = 1_000
MAX_FEATURES = 32
MAX_GRID_POINTS = 20


def _class_one_scores(estimator, X):
    """Predicted probability of class 1, or decision scores when unavailable.

    Returns (scores, semantics) where semantics is
    "predicted_probability_class_1" or "decision_function".
    """
    classes = np.asarray(estimator.classes_)
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(X)
        class_index = int(np.where(classes == 1)[0][0])
        return probabilities[:, class_index], "predicted_probability_class_1"
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=np.float64)
        if scores.ndim == 1:
            return scores, "decision_function"
    raise ValueError(
        "Partial dependence requires predict_proba or decision_function on the fitted estimator"
    )


def held_out_partial_dependence(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    feature_index: int,
    *,
    random_state: int = 42,
    grid_points: int = 10,
) -> dict:
    """Partial dependence and ICE curves on the untouched stratified holdout.

    The estimator is fitted once on a stratified 75% training split. The
    grid for the chosen feature comes from training quantiles only, then
    every holdout row is copied with that feature set to each grid value;
    the PDP is the mean curve and ICE curves are the per-row curves.
    Correlated features caveat applies: PDP averages over the marginal
    holdout distribution, which may create unrealistic combinations.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or not len(X) or not X.shape[1]:
        raise ValueError("X must be a non-empty two-dimensional feature matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one target for each row in X")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric values")
    try:
        y_numeric = y.astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError("y must contain finite numeric class labels") from None
    if not np.isfinite(y_numeric).all():
        raise ValueError("y must contain finite numeric class labels")
    if len(X) > MAX_SAMPLES:
        raise ValueError(f"Partial dependence is limited to {MAX_SAMPLES} samples")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Partial dependence is limited to {MAX_FEATURES} features")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    classes, class_counts = np.unique(y_numeric, return_counts=True)
    if len(classes) != 2 or set(classes.tolist()) != {0.0, 1.0}:
        raise ValueError("Partial dependence requires exactly the two classes 0 and 1")
    if int(class_counts.min()) < 3:
        raise ValueError("Each class needs at least three samples for a held-out split")
    if isinstance(feature_index, bool) or not isinstance(feature_index, int):
        raise ValueError("feature_index must be an integer index")
    if not 0 <= feature_index < X.shape[1]:
        raise ValueError("feature_index is outside the feature range")
    if not isinstance(grid_points, int) or isinstance(grid_points, bool) or not 5 <= grid_points <= MAX_GRID_POINTS:
        raise ValueError(f"grid_points must be between 5 and {MAX_GRID_POINTS}")
    if not isinstance(random_state, int) or isinstance(random_state, bool) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2^32-1")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_numeric, test_size=0.25, random_state=random_state, stratify=y_numeric
    )
    estimator.fit(X_train, y_train.astype(int))

    grid_values = np.unique(np.quantile(X_train[:, feature_index], np.linspace(0.0, 1.0, grid_points)))
    ice_curves = []
    semantics = None
    for value in grid_values:
        modified = X_test.copy()
        modified[:, feature_index] = float(value)
        scores, semantics = _class_one_scores(estimator, modified, )
        ice_curves.append(scores)
    ice = np.column_stack(ice_curves)  # rows: holdout samples, cols: grid values
    pdp = ice.mean(axis=0)
    ice_std = ice.std(axis=0)

    return {
        "feature_index": int(feature_index),
        "feature": str(feature_names[feature_index]),
        "feature_names": list(feature_names),
        "grid_values": [float(value) for value in grid_values],
        "pdp_values": [float(value) for value in pdp],
        "ice_std": [float(value) for value in ice_std],
        "ice_curves": [[float(value) for value in row] for row in ice],
        "score_semantics": semantics,
        "test_fraction": 0.25,
        "split": "stratified train_test_split; model fit on train rows; PDP/ICE averaged over untouched holdout rows with the feature set to training-quantile grid values",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "grid_source": "training quantiles only (no holdout leakage into the grid)",
        "random_state": random_state,
        "limitations": [
            "PDP averages over the marginal holdout distribution; with correlated features it can average over unrealistic feature combinations.",
            "ICE spread (ice_std) shows heterogeneity the PDP mean hides; a flat PDP can still hide opposing individual curves.",
            "Results describe this dataset, split, estimator, and seed only; decision-function semantics are not probabilities." if semantics == "decision_function" else "Results describe this dataset, split, estimator, and seed only; scores are raw predicted probabilities, not calibrated unless the estimator calibrates them.",
        ],
    }
