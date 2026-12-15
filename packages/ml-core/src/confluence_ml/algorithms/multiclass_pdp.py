"""Bounded held-out partial dependence (PDP) and ICE curves per class.

The binary PDP module averages one scalar output (class-1 probability
or decision score). This is its multiclass counterpart: every
holdout row is copied with the chosen feature set to each
training-quantile grid value, the full per-class output vector is
recorded, and PDP/ICE curves are reported per class. For probability
outputs the per-class PDPs sum to 1 at every grid point (asserted in
tests); decision-function scores carry no such constraint and are
labeled as such.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

MAX_SAMPLES = 1_000
MAX_FEATURES = 32
MAX_GRID_POINTS = 20


def _output_matrix(estimator, X):
    """Per-class outputs: probabilities when available, else decision scores."""
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X), dtype=float)
        if proba.ndim == 2 and np.all(np.isfinite(proba)):
            return proba, "predicted_probability_per_class"
    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=float)
        if scores.ndim == 2 and np.all(np.isfinite(scores)):
            return scores, "decision_function_per_class"
    raise ValueError(
        "Multiclass partial dependence requires predict_proba or decision_function on the fitted estimator"
    )


def held_out_multiclass_partial_dependence(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    feature_index: int,
    *,
    random_state: int = 42,
    grid_points: int = 10,
) -> dict:
    """Per-class partial dependence and ICE curves on the untouched holdout.

    The estimator is fitted once on a stratified 75% training split.
    The grid for the chosen feature comes from training quantiles only,
    then every holdout row is copied with that feature set to each grid
    value; the PDP per class is the mean curve and ICE curves are the
    per-row curves. Correlated features caveat applies: PDP averages
    over the marginal holdout distribution, which may create
    unrealistic combinations.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or not len(X) or not X.shape[1]:
        raise ValueError("X must be a non-empty two-dimensional feature matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one target for each row in X")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric values")
    if len(X) > MAX_SAMPLES:
        raise ValueError(f"Multiclass partial dependence is limited to {MAX_SAMPLES} samples")
    if len(X) < 120:
        raise ValueError("Multiclass partial dependence needs at least 120 samples for a stratified holdout")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Multiclass partial dependence is limited to {MAX_FEATURES} features")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 3:
        raise ValueError("Multiclass partial dependence requires at least three classes")
    if int(class_counts.min()) < 20:
        raise ValueError("Each class needs at least 20 samples for a stratified holdout")
    if isinstance(feature_index, bool) or not isinstance(feature_index, int):
        raise ValueError("feature_index must be an integer index")
    if not 0 <= feature_index < X.shape[1]:
        raise ValueError("feature_index is outside the feature range")
    if not isinstance(grid_points, int) or isinstance(grid_points, bool) or not 5 <= grid_points <= MAX_GRID_POINTS:
        raise ValueError(f"grid_points must be between 5 and {MAX_GRID_POINTS}")
    if not isinstance(random_state, int) or isinstance(random_state, bool) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2^32-1")

    # Remap labels to 0..K-1 by sorted class order (stratified split parity).
    remap = {v: i for i, v in enumerate(classes)}
    try:
        y_index = np.array([remap[v] for v in y], dtype=int)
    except KeyError:
        y_index = np.searchsorted(classes, y).astype(int)

    X_train, X_test, y_train, _y_test = train_test_split(
        X, y_index, test_size=0.25, random_state=random_state, stratify=y_index
    )
    estimator.fit(X_train, y_train)

    grid_values = np.unique(np.quantile(X_train[:, feature_index], np.linspace(0.0, 1.0, grid_points)))
    semantics = None
    # outputs[grid][row, class]
    per_grid = []
    for value in grid_values:
        modified = X_test.copy()
        modified[:, feature_index] = float(value)
        scores, semantics = _output_matrix(estimator, modified)
        if scores.shape[0] != len(X_test) or scores.shape[1] != len(classes):
            raise ValueError("Estimator outputs must have one column per class")
        per_grid.append(scores)
    stacked = np.stack(per_grid, axis=2)  # [rows, classes, grid]

    per_class = []
    for c in range(len(classes)):
        ice = stacked[:, c, :]
        per_class.append({
            "class_label": int(classes[c]),
            "pdp_values": [float(v) for v in ice.mean(axis=0)],
            "ice_std": [float(v) for v in ice.std(axis=0)],
            "ice_curves": [[float(v) for v in row] for row in ice],
        })

    return {
        "method": "held_out_multiclass_partial_dependence",
        "feature_index": int(feature_index),
        "feature": str(feature_names[feature_index]),
        "feature_names": list(feature_names),
        "grid_values": [float(value) for value in grid_values],
        "classes": [int(c) for c in classes],
        "per_class": per_class,
        "score_semantics": semantics,
        "test_fraction": 0.25,
        "split": "stratified train_test_split; model fit on train rows; per-class PDP/ICE averaged over untouched holdout rows with the feature set to training-quantile grid values",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "grid_source": "training quantiles only (no holdout leakage into the grid)",
        "random_state": random_state,
        "limitations": [
            "PDP averages over the marginal holdout distribution; with correlated features it can average over unrealistic feature combinations.",
            "ICE spread shows heterogeneity the PDP mean hides; a flat per-class PDP can still hide opposing individual curves.",
            "Results describe this dataset, split, estimator, and seed only; decision-function semantics are not probabilities." if semantics == "decision_function_per_class" else "Results describe this dataset, split, estimator, and seed only; scores are raw predicted probabilities, not calibrated unless the estimator calibrates them.",
        ],
    }
