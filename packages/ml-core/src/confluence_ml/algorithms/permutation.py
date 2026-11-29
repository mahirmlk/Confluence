"""Bounded held-out permutation importance for classification estimators."""

from __future__ import annotations

import numpy as np
from sklearn.inspection import permutation_importance
from sklearn.metrics import get_scorer
from sklearn.model_selection import train_test_split


SUPPORTED_SCORING = ("accuracy", "balanced_accuracy", "f1_macro")
MAX_SAMPLES = 1_000
MAX_FEATURES = 32
MAX_REPEATS = 10
MAX_PERMUTED_PREDICTION_ROWS = 50_000


def held_out_permutation_importance(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    scoring: str = "accuracy",
    n_repeats: int = 5,
    random_state: int = 42,
) -> dict:
    """Fit once on a stratified training split and permute held-out columns.

    The returned repeat standard deviation describes variation across these
    random permutations; it is not a confidence interval over a population.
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
        finite_targets = np.isfinite(y.astype(np.float64))
    except (TypeError, ValueError):
        raise ValueError("y must contain finite numeric class labels") from None
    if not finite_targets.all():
        raise ValueError("y must contain finite numeric class labels")
    if len(X) > MAX_SAMPLES:
        raise ValueError(f"Permutation importance is limited to {MAX_SAMPLES} samples")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Permutation importance is limited to {MAX_FEATURES} features")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    if scoring not in SUPPORTED_SCORING:
        raise ValueError(f"scoring must be one of {', '.join(SUPPORTED_SCORING)}")
    if not isinstance(n_repeats, int) or not 2 <= n_repeats <= MAX_REPEATS:
        raise ValueError(f"n_repeats must be between 2 and {MAX_REPEATS}")
    if not isinstance(random_state, int) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2^32-1")

    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Permutation importance requires at least two classes")
    if int(class_counts.min()) < 3:
        raise ValueError("Each class needs at least three samples for a held-out split")

    # Keep the split exactly 75/25. Increase the requested sample count when
    # the held-out quarter cannot contain one row from every class.
    test_rows = int(np.ceil(0.25 * len(y)))
    if test_rows < len(classes):
        raise ValueError("At least one held-out row per class is required; increase n_samples")
    if test_rows * X.shape[1] * n_repeats > MAX_PERMUTED_PREDICTION_ROWS:
        raise ValueError("Requested repeat, feature, and holdout sizes exceed the computation limit")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=random_state,
        stratify=y,
    )
    estimator.fit(X_train, y_train)
    # The sklearn result object intentionally contains only permutation
    # distributions. Measure the untouched baseline separately on the same
    # holdout, using the exact scorer passed to permutation_importance.
    baseline_score = get_scorer(scoring)(estimator, X_test, y_test)
    result = permutation_importance(
        estimator,
        X_test,
        y_test,
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=random_state,
        n_jobs=1,
    )
    features = [
        {
            "feature": str(feature_names[index]),
            "feature_index": index,
            "importance_mean": float(result.importances_mean[index]),
            "importance_repeat_std": float(result.importances_std[index]),
            "importance_repeats": [float(value) for value in result.importances[index]],
        }
        for index in range(X.shape[1])
    ]
    features.sort(key=lambda item: (-item["importance_mean"], item["feature_index"]))
    return {
        "scoring": scoring,
        "baseline_score": float(baseline_score),
        "n_repeats": n_repeats,
        "random_state": random_state,
        "test_fraction": 0.25,
        "split": "stratified train_test_split; model fit on train rows; importance scored on untouched test rows",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "features": features,
        "repeat_std_note": "Standard deviation across permutation repeats; not a confidence interval.",
        "limitations": [
            "Importance is the held-out score decrease after shuffling one feature; it is not a causal effect.",
            "Correlated features can mask or share importance because each column is shuffled independently.",
            "Results describe this generated dataset, split, estimator, metric, and random seed only.",
        ],
    }
