"""Bounded single-feature counterfactuals for multiclass held-out classifiers.

The binary counterfactual module flips the first misclassified
holdout sample to its true label. This is its multiclass counterpart:
the desired label is the sample's true class among K >= 3, the search
runs over training-quantile candidate values per mutable feature, and
the winning change is the closest (training-std-normalized) single
feature change whose prediction becomes the true class. A
counterfactual is a hypothetical model input, not a causal claim
that changing the real-world feature would change the outcome.
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split


MAX_SAMPLES = 1_000
MAX_FEATURES = 32
DEFAULT_CANDIDATES = 41


def _predicted_probability(estimator, row, classes, desired_index):
    """Return (predicted_label, probability_of_desired_or_None)."""
    prediction = estimator.predict(row.reshape(1, -1))[0]
    probability = None
    if hasattr(estimator, "predict_proba"):
        try:
            probabilities = estimator.predict_proba(row.reshape(1, -1))[0]
            probability = float(probabilities[desired_index])
        except (ValueError, IndexError):
            probability = None
    return prediction, probability


def held_out_multiclass_counterfactual(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    immutable_feature_index: int | None = None,
    random_state: int = 42,
    candidate_count: int = DEFAULT_CANDIDATES,
) -> dict:
    """Find the smallest single-feature change flipping a misclassified
    held-out sample to its true class.

    The estimator is fitted once on a stratified 75% training split; the
    counterfactual search runs only on the first misclassified held-out
    sample, over training-quantile candidate values per mutable feature.
    Distance is normalized by each feature's training standard deviation.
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
        raise ValueError(f"Multiclass counterfactual search is limited to {MAX_SAMPLES} samples")
    if len(X) < 120:
        raise ValueError("Multiclass counterfactual search needs at least 120 samples")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Multiclass counterfactual search is limited to {MAX_FEATURES} features")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 3:
        raise ValueError("Multiclass counterfactual search requires at least three classes")
    if int(class_counts.min()) < 20:
        raise ValueError("Each class needs at least 20 samples for a stratified holdout")
    if immutable_feature_index is not None:
        if isinstance(immutable_feature_index, bool) or not isinstance(immutable_feature_index, int):
            raise ValueError("immutable_feature_index must be an integer index or None")
        if not 0 <= immutable_feature_index < X.shape[1]:
            raise ValueError("immutable_feature_index is outside the feature range")
    if not isinstance(random_state, int) or isinstance(random_state, bool) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2^32-1")
    if not isinstance(candidate_count, int) or isinstance(candidate_count, bool) or not 5 <= candidate_count <= 81:
        raise ValueError("candidate_count must be between 5 and 81")

    # Remap labels to 0..K-1 by sorted class order for stratified split parity.
    remap = {v: i for i, v in enumerate(classes)}
    try:
        y_index = np.array([remap[v] for v in y], dtype=int)
    except KeyError:
        y_index = np.searchsorted(classes, y).astype(int)

    indices = np.arange(len(y_index))
    train_idx, test_idx = train_test_split(
        indices, test_size=0.25, random_state=random_state, stratify=y_index
    )
    X_train, y_train = X[train_idx], y_index[train_idx]
    X_test, y_test = X[test_idx], y_index[test_idx]
    estimator.fit(X_train, y_train)

    base = {
        "test_fraction": 0.25,
        "split": "stratified train_test_split; model fit on train rows; counterfactual searched on the first misclassified holdout sample",
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "random_state": random_state,
        "immutable_feature_index": immutable_feature_index,
        "classes": [int(c) for c in classes],
        "n_classes": int(len(classes)),
        "limitations": [
            "A counterfactual is a hypothetical model input; it does not prove changing the real-world feature would change the outcome.",
            "Only single-feature changes over training quantiles are searched; plausibility and feature correlations are not enforced beyond the stated bounds.",
            "Results describe this dataset, split, estimator, and seed only; the first misclassified holdout sample is examined, not every error.",
        ],
    }

    predictions = estimator.predict(X_test)
    misclassified = [position for position, predicted in enumerate(predictions) if predicted != y_test[position]]
    base["n_misclassified"] = int(len(misclassified))
    if not misclassified:
        return {
            **base,
            "status": "no-misclassified-holdout-sample",
            "found": False,
            "sample": None,
            "counterfactual": None,
            "best_attempt": None,
        }

    position = misclassified[0]
    sample_row = X_test[position].copy()
    true_index = int(y_test[position])
    true_label = int(classes[true_index])
    predicted_label_raw, probability_true = _predicted_probability(
        estimator, sample_row, estimator.classes_, true_index
    )
    sample = {
        "holdout_position": int(position),
        "original_index": int(test_idx[position]),
        "features": [float(value) for value in sample_row],
        "feature_names": list(feature_names),
        "true_label": true_label,
        "predicted_label": int(classes[int(predicted_label_raw)]),
        "probability_true_class": probability_true,
    }

    train_std = X_train.std(axis=0)
    train_min = X_train.min(axis=0)
    train_max = X_train.max(axis=0)
    best = None
    best_attempt = None
    quantiles = np.linspace(0.0, 1.0, candidate_count)
    for feature_index in range(X.shape[1]):
        if feature_index == immutable_feature_index:
            continue
        scale = float(train_std[feature_index])
        if scale <= 0:
            continue
        candidates = np.unique(np.quantile(X_train[:, feature_index], quantiles))
        for candidate in candidates:
            candidate = float(candidate)
            if candidate == float(sample_row[feature_index]):
                continue
            if candidate < float(train_min[feature_index]) or candidate > float(train_max[feature_index]):
                continue
            trial = sample_row.copy()
            trial[feature_index] = candidate
            trial_prediction, trial_probability = _predicted_probability(
                estimator, trial, estimator.classes_, true_index
            )
            distance = abs(candidate - float(sample_row[feature_index])) / scale
            attempt = {
                "changed_feature_index": int(feature_index),
                "changed_feature": str(feature_names[feature_index]),
                "from": float(sample_row[feature_index]),
                "to": candidate,
                "normalized_distance": float(distance),
                "predicted_label": int(classes[int(trial_prediction)]),
                "probability_desired_class": trial_probability,
                "features": [float(value) for value in trial],
            }
            if int(trial_prediction) == true_index:
                if best is None or distance < best["normalized_distance"]:
                    best = attempt
            elif trial_probability is not None:
                if best_attempt is None or trial_probability > best_attempt["probability_desired_class"]:
                    best_attempt = attempt

    if best is not None:
        return {
            **base,
            "status": "found",
            "found": True,
            "sample": sample,
            "counterfactual": best,
            "best_attempt": None,
        }
    return {
        **base,
        "status": "no-single-feature-flip",
        "found": False,
        "sample": sample,
        "counterfactual": None,
        "best_attempt": best_attempt,
    }
