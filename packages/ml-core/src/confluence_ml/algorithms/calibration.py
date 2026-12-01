"""Held-out classification probability diagnostics without fitting a calibrator."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

MAX_SAMPLES = 1_000
N_BINS = 10


def held_out_calibration_diagnostics(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_bins: int = N_BINS,
    random_state: int = 42,
) -> dict:
    """Report raw binary classifier probabilities on one stratified holdout.

    The estimator is fit only on the training split. No probability calibration
    map is fit, and the returned holdout should be treated as diagnostic evidence,
    not a tuning or final test set.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or not len(X) or not X.shape[1]:
        raise ValueError("X must be a non-empty two-dimensional feature matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one target for each row in X")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Calibration diagnostics require integer class labels")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric values")
    try:
        finite_targets = np.isfinite(y.astype(np.float64))
    except (TypeError, ValueError):
        raise ValueError("y must contain finite numeric class labels") from None
    if not finite_targets.all():
        raise ValueError("y must contain finite numeric class labels")
    if len(X) > MAX_SAMPLES:
        raise ValueError(f"Calibration diagnostics are limited to {MAX_SAMPLES} samples")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or not 2 <= n_bins <= 20:
        raise ValueError("n_bins must be an integer from 2 through 20")
    if isinstance(random_state, bool) or not isinstance(random_state, int) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2**32-1")

    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Calibration diagnostics currently require exactly two classes")
    if int(counts.min()) < 3:
        raise ValueError("Each class needs at least three samples for a stratified holdout")
    test_rows = int(np.ceil(0.25 * len(y)))
    if test_rows < len(classes) or len(y) - test_rows < len(classes):
        raise ValueError("Increase n_samples to keep both classes in train and holdout rows")
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("Calibration diagnostics require an estimator with predict_proba")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    estimator.fit(X_train, y_train)
    model_classes = np.asarray(estimator.classes_)
    if len(model_classes) != 2 or not np.array_equal(model_classes, classes):
        raise ValueError("The fitted estimator did not retain both expected classes")
    probability_matrix = np.asarray(estimator.predict_proba(X_test), dtype=np.float64)
    if probability_matrix.shape != (len(y_test), 2) or not np.isfinite(probability_matrix).all():
        raise ValueError("predict_proba must return finite probabilities for both classes")
    if np.any(probability_matrix < 0) or np.any(probability_matrix > 1):
        raise ValueError("predict_proba values must lie between 0 and 1")
    row_sums = probability_matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, rtol=1e-7, atol=1e-9):
        raise ValueError("predict_proba rows must sum to 1")

    positive_class = classes[1]
    positive_index = int(np.flatnonzero(model_classes == positive_class)[0])
    positive_probability = probability_matrix[:, positive_index]
    positive_target = (y_test == positive_class).astype(np.int8)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for index in range(n_bins):
        selected = (positive_probability >= edges[index]) & (
            positive_probability <= edges[index + 1]
            if index == n_bins - 1
            else positive_probability < edges[index + 1]
        )
        count = int(selected.sum())
        bins.append({
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": count,
            "mean_confidence": (
                float(positive_probability[selected].mean()) if count else None
            ),
            "observed_positive_rate": (
                float(positive_target[selected].mean()) if count else None
            ),
        })

    return {
        "schema_version": 1,
        "positive_class": int(positive_class),
        "n_train": int(len(y_train)),
        "n_test": int(len(y_test)),
        "test_fraction": 0.25,
        "random_state": random_state,
        "n_bins": n_bins,
        "brier_score": float(brier_score_loss(
            positive_target, positive_probability, pos_label=1
        )),
        "log_loss": float(log_loss(y_test, probability_matrix, labels=model_classes)),
        "bins": bins,
        "score_semantics": "raw_model_probabilities_uncalibrated",
        "calibrator_fitted": False,
        "holdout_scores": [
            {"probability": float(score), "is_positive": bool(target)}
            for score, target in zip(positive_probability, positive_target, strict=True)
        ],
        "limitations": [
            "The estimator was refit on a stratified 75/25 split; no calibration map was fitted.",
            "This single holdout is diagnostic evidence, not a tuning set or final unbiased test after repeated inspection.",
            "Uniform-width bins may be empty or contain few rows; read each bin count before interpreting its rate.",
            "Brier score and log loss combine calibration, discrimination, and outcome uncertainty; neither isolates calibration by itself.",
            "Only the probability of the numerically larger class is plotted in this binary pilot.",
        ],
    }
