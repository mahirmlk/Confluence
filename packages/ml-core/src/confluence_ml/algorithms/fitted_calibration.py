"""Fitted probability calibration with a strictly held-out test split.

Protocol (no test leakage): the base estimator is fit on the training
split only; a Platt (sigmoid) or isotonic calibrator is then fit on a
separate calibration split via CalibratedClassifierCV(cv='prefit'); raw
vs calibrated probabilities are compared on a third, untouched test
split. The existing raw diagnostics module deliberately fits no
calibrator — this module is the fitted counterpart, and both report
expected calibration error (ECE), Brier score, and log loss so the
effect of fitting is measured rather than assumed.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.model_selection import train_test_split

MAX_SAMPLES = 2_000
METHODS = ("sigmoid", "isotonic")
METHOD_DESCRIPTIONS = {
    "sigmoid": "Platt scaling: logistic map of the base scores fit on the calibration split.",
    "isotonic": "Isotonic regression: non-decreasing piecewise-constant probability map fit on the calibration split (data-hungry; needs a large calibration split).",
}


def _validate_bounded(name, value, low, high, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not float(value).is_integer():
        raise ValueError(f"{name} must be an integer")
    if not low <= float(value) <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value) if integer else float(value)


def _positive_probabilities(model, X, positive_index):
    proba = np.asarray(model.predict_proba(X), dtype=float)
    if proba.shape != (len(X), 2) or not np.all(np.isfinite(proba)):
        raise ValueError("predict_proba must return finite probabilities for both classes")
    return np.clip(proba[:, positive_index], 0.0, 1.0)


def _reliability_bins(y_true, probs, n_bins):
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for index in range(n_bins):
        selected = (probs >= edges[index]) & (
            probs <= edges[index + 1] if index == n_bins - 1 else probs < edges[index + 1]
        )
        count = int(selected.sum())
        bins.append({
            "bin": index,
            "lower": float(edges[index]),
            "upper": float(edges[index + 1]),
            "count": count,
            "mean_predicted": float(probs[selected].mean()) if count else None,
            "empirical_rate": float(y_true[selected].mean()) if count else None,
        })
    return bins


def _metrics(y_true, probs, n_bins):
    bins = _reliability_bins(y_true, probs, n_bins)
    total = len(y_true)
    ece = 0.0
    for b in bins:
        if b["count"] and b["mean_predicted"] is not None:
            ece += (b["count"] / total) * abs(b["mean_predicted"] - b["empirical_rate"])
    clipped = np.clip(probs, 1e-15, 1 - 1e-15)
    return {
        "ece": float(ece),
        "brier": float(brier_score_loss(y_true, probs)),
        "log_loss": float(log_loss(y_true, clipped, labels=[0, 1])),
        "accuracy_at_0_5": float(accuracy_score(y_true, (probs >= 0.5).astype(int))),
        "bins": bins,
    }


def held_out_fitted_calibration(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    method: str = "sigmoid",
    n_bins: int = 10,
    random_state: int = 42,
) -> dict:
    if method not in METHODS:
        raise ValueError(f"Unknown calibration method {method!r}. Expected one of: {', '.join(METHODS)}")
    n_bins = _validate_bounded("Bins", n_bins, 2, 20, integer=True)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).ravel()
    if X.ndim != 2 or X.shape[0] != len(y) or X.shape[0] < 100 or X.shape[0] > MAX_SAMPLES:
        raise ValueError(f"Fitted calibration needs 100-{MAX_SAMPLES} rows matching y")
    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix must contain only finite values")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) != 2 or int(counts.min()) < 30:
        raise ValueError("Fitted calibration needs exactly two classes with at least 30 rows each")
    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature names must match the feature matrix width")
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("Fitted calibration requires an estimator with predict_proba (or a decision_function the calibrator can wrap)")

    # 60% train / 20% calibration / 20% test, stratified at both steps.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y, test_size=0.4, random_state=random_state, stratify=y
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=random_state + 1, stratify=y_rest
    )

    base = clone(estimator).fit(X_train, y_train)
    model_classes = np.asarray(base.classes_)
    positive_index = int(np.flatnonzero(model_classes == classes[1])[0])
    target_test = (y_test == classes[1]).astype(int)

    calibrated = CalibratedClassifierCV(base, method=method, cv="prefit")
    calibrated.fit(X_cal, y_cal)

    raw_probs = _positive_probabilities(base, X_test, positive_index)
    fitted_probs = _positive_probabilities(calibrated, X_test, positive_index)
    raw = _metrics(target_test, raw_probs, n_bins)
    fitted = _metrics(target_test, fitted_probs, n_bins)

    return {
        "method": method,
        "method_description": METHOD_DESCRIPTIONS[method],
        "score_semantics": (
            "Positive-class probabilities. Base fit on the 60% train split; calibrator fit on the separate "
            "20% calibration split (cv='prefit'); raw vs fitted compared on the untouched 20% test split. "
            "ECE uses equal-width bins over predicted probability."
        ),
        "n_bins": n_bins,
        "n_train": int(len(X_train)),
        "n_calibration": int(len(X_cal)),
        "n_test": int(len(X_test)),
        "raw": {key: raw[key] for key in ("ece", "brier", "log_loss", "accuracy_at_0_5")},
        "fitted": {key: fitted[key] for key in ("ece", "brier", "log_loss", "accuracy_at_0_5")},
        "raw_bins": raw["bins"],
        "fitted_bins": fitted["bins"],
        "ece_improvement": float(raw["ece"] - fitted["ece"]),
        "brier_improvement": float(raw["brier"] - fitted["brier"]),
        "feature_names": list(feature_names),
    }
