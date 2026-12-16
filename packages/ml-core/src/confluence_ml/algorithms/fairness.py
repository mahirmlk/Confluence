"""Held-out classifier slices for user-defined feature groups in numeric data."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

MAX_SAMPLES = 1_000


def held_out_group_diagnostics(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    group_feature_index: int = 0,
    group_quantile: float = 0.5,
    random_state: int = 42,
) -> dict:
    """Fit only on train rows; return raw binary scores grouped by a chosen feature.

    The feature cutoff defines exploratory slices; these are not sensitive or
    protected groups and are not evidence for a universal fairness conclusion.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or not len(X) or X.shape[1] < 2:
        raise ValueError("X must be a non-empty two-dimensional feature matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one target for each row in X")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Group diagnostics require integer class labels")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric values")
    if len(X) < 40 or len(X) > MAX_SAMPLES:
        raise ValueError(f"Group diagnostics require 40 through {MAX_SAMPLES} samples")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    if isinstance(group_feature_index, bool) or not isinstance(group_feature_index, int):
        raise ValueError("group_feature_index must select an existing feature")
    if not 0 <= group_feature_index < X.shape[1]:
        raise ValueError("group_feature_index must select an existing feature")
    if isinstance(group_quantile, bool) or not isinstance(group_quantile, (int, float)) \
        or not np.isfinite(group_quantile) or not 0.25 <= group_quantile <= 0.75:
        raise ValueError("group_quantile must be between 0.25 and 0.75")
    if isinstance(random_state, bool) or not isinstance(random_state, int) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2**32-1")
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("Group diagnostics require an estimator with predict_proba")

    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Group diagnostics currently require exactly two classes")
    if int(class_counts.min()) < 4:
        raise ValueError("Each class needs at least four samples for stratified group holdout")

    test_rows = int(np.ceil(0.25 * len(y)))
    if test_rows < 4 or len(y) - test_rows < 4:
        raise ValueError("Increase sample count to include all group/class cells in train and holdout")

    train_indices, test_indices = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=random_state, stratify=y
    )
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    # Define the exploratory slice boundary on training rows only so holdout
    # feature values cannot influence the threshold used to describe them.
    cutoff = float(np.quantile(X_train[:, group_feature_index], group_quantile))
    group_codes = (X[:, group_feature_index] >= cutoff).astype(np.int8)
    group_train, group_test = group_codes[train_indices], group_codes[test_indices]
    group_counts = np.bincount(group_codes, minlength=2)
    if int(group_counts.min()) < 4:
        raise ValueError("The selected feature cutoff needs at least four rows in each group")
    estimator.fit(X_train, y_train)
    model_classes = np.asarray(estimator.classes_)
    if len(model_classes) != 2 or not np.array_equal(model_classes, classes):
        raise ValueError("The fitted estimator did not retain both expected classes")
    probabilities = np.asarray(estimator.predict_proba(X_test), dtype=np.float64)
    if probabilities.shape != (len(y_test), 2) or not np.isfinite(probabilities).all():
        raise ValueError("predict_proba must return finite probabilities for both classes")
    if np.any(probabilities < 0) or np.any(probabilities > 1):
        raise ValueError("predict_proba values must lie between 0 and 1")
    if not np.allclose(probabilities.sum(axis=1), 1.0, rtol=1e-7, atol=1e-9):
        raise ValueError("predict_proba rows must sum to 1")

    positive_class = classes[1]
    positive_index = int(np.flatnonzero(model_classes == positive_class)[0])
    holdout_scores = [
        {
            "probability": float(probabilities[index, positive_index]),
            "is_positive": bool(y_test[index] == positive_class),
            "group_code": int(group_test[index]),
        }
        for index in range(len(y_test))
    ]
    return {
        "schema_version": 1,
        "positive_class": int(positive_class),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_fraction": 0.25,
        "random_state": random_state,
        "group_feature_index": group_feature_index,
        "group_feature": feature_names[group_feature_index],
        "group_quantile": float(group_quantile),
        "group_cutoff": cutoff,
        "group_labels": [
            f"{feature_names[group_feature_index]} below cutoff",
            f"{feature_names[group_feature_index]} at or above cutoff",
        ],
        "group_train_counts": [int(np.sum(group_train == code)) for code in (0, 1)],
        "holdout_scores": holdout_scores,
        "limitations": [
            "Groups are exploratory slices defined from the user-selected feature cutoff in this selected dataset; they are not sensitive or protected groups.",
            "The selected feature defines slices only; the split is stratified on the target label alone. It is not a sensitive-attribute inference or a causal explanation.",
            "All metrics describe one seeded holdout from the selected data. Small group or outcome counts produce wide uncertainty intervals.",
            "Group metric differences are descriptive and do not establish discrimination, legal compliance, or a universal fairness judgment.",
            "Threshold scenarios reuse the same holdout and may overfit if repeatedly used to select a model or threshold.",
        ],
    }
