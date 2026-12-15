"""Multiclass temperature-scaling calibration with a held-out test split.

The fitted-calibration module is binary-only (Platt/isotonic on the
positive class). This is its multiclass counterpart: the base
estimator is fit on the 60% train split, a single temperature T is
fit on the separate 20% calibration split by minimizing negative
log-likelihood (golden-section search over log T — deterministic, no
scipy), and raw vs tempered probabilities are compared on the
untouched 20% test split. Temperature scaling divides the class
scores by T before softmax; it cannot change the argmax, so accuracy
is invariant by construction and only probability quality moves.

Score source is labeled honestly: decision_function logits when the
estimator provides them, otherwise log-probabilities used as
pseudo-logits (temperature on log-probs is power scaling — still a
valid one-parameter calibration map, but a different one). Metrics:
multiclass log loss, multiclass Brier score (summed over classes),
accuracy, and macro one-vs-rest ECE (per-class binary ECE averaged).
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, log_loss
from sklearn.model_selection import train_test_split

MAX_SAMPLES = 2_000
METHOD = "temperature-scaling"


def _validate_bounded(name, value, low, high, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not float(value).is_integer():
        raise ValueError(f"{name} must be an integer")
    if not low <= float(value) <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value) if integer else float(value)


def _scores_and_semantics(model, X):
    if hasattr(model, "decision_function"):
        scores = np.asarray(model.decision_function(X), dtype=float)
        if scores.ndim == 2 and np.all(np.isfinite(scores)):
            return scores, "decision_function logits divided by the fitted temperature before softmax"
    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X), dtype=float)
        if proba.ndim == 2 and np.all(np.isfinite(proba)) and np.all(proba >= 0) and np.all(proba <= 1):
            return np.log(np.clip(proba, 1e-15, 1.0)), "clipped log-probability pseudo-logits divided by the fitted temperature (power scaling on probabilities)"
    raise ValueError("Multiclass temperature calibration requires decision_function or valid predict_proba outputs")


def _softmax(scores):
    shifted = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def _nll(scores, y_index, temperature):
    probs = _softmax(scores / temperature)
    picked = np.clip(probs[np.arange(len(y_index)), y_index], 1e-15, 1.0)
    return float(-np.log(picked).mean())


def _fit_temperature(scores, y_index):
    # Golden-section search over log(T) in [log(0.05), log(20)].
    lo, hi = np.log(0.05), np.log(20.0)
    inv_phi = (np.sqrt(5.0) - 1.0) / 2.0
    c = hi - inv_phi * (hi - lo)
    d = lo + inv_phi * (hi - lo)
    fc = _nll(scores, y_index, float(np.exp(c)))
    fd = _nll(scores, y_index, float(np.exp(d)))
    for _ in range(120):
        if fc < fd:
            hi, d, fd = d, c, fc
            c = hi - inv_phi * (hi - lo)
            fc = _nll(scores, y_index, float(np.exp(c)))
        else:
            lo, c, fc = c, d, fd
            d = lo + inv_phi * (hi - lo)
            fd = _nll(scores, y_index, float(np.exp(d)))
    return float(np.exp((lo + hi) / 2.0))


def _reliability_bins(target, probs, n_bins):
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
            "empirical_rate": float(target[selected].mean()) if count else None,
        })
    return bins


def _ece(bins, total):
    return float(sum(
        (b["count"] / total) * abs(b["mean_predicted"] - b["empirical_rate"])
        for b in bins if b["count"] and b["mean_predicted"] is not None
    ))


def _side_metrics(y_index, probs, classes, n_bins):
    n_classes = len(classes)
    per_class_ece = []
    per_class_bins = []
    for class_pos in range(n_classes):
        target = (y_index == class_pos).astype(float)
        bins = _reliability_bins(target, probs[:, class_pos], n_bins)
        per_class_bins.append(bins)
        per_class_ece.append(_ece(bins, len(y_index)))
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_index)), y_index] = 1.0
    return {
        "log_loss": float(log_loss(y_index, np.clip(probs, 1e-15, 1.0), labels=list(range(n_classes)))),
        "brier": float(np.mean(np.sum((probs - onehot) ** 2, axis=1))),
        "accuracy": float(accuracy_score(y_index, np.argmax(probs, axis=1))),
        "macro_ovr_ece": float(np.mean(per_class_ece)),
        "per_class_ece": [float(v) for v in per_class_ece],
        "per_class_bins": per_class_bins,
    }


def held_out_multiclass_temperature_calibration(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    n_bins: int = 10,
    random_state: int = 42,
) -> dict:
    n_bins = _validate_bounded("Bins", n_bins, 2, 20, integer=True)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    if X.ndim != 2 or X.shape[0] != len(y) or X.shape[0] < 150 or X.shape[0] > MAX_SAMPLES:
        raise ValueError(f"Multiclass temperature calibration needs 150-{MAX_SAMPLES} rows matching y")
    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix must contain only finite values")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 3 or int(counts.min()) < 30:
        raise ValueError("Multiclass temperature calibration needs at least three classes with at least 30 rows each")
    if not np.issubdtype(y.dtype, np.integer):
        y_index_all = np.searchsorted(classes, y)
    else:
        y_index_all = y.astype(int).copy()
        # Remap arbitrary integer labels to 0..K-1 by sorted class order.
        remap = {int(c): i for i, c in enumerate(classes)}
        y_index_all = np.array([remap[int(v)] for v in y], dtype=int)
    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature names must match the feature matrix width")

    # 60% train / 20% calibration / 20% test, stratified at both steps.
    X_train, X_rest, y_train, y_rest = train_test_split(
        X, y_index_all, test_size=0.4, random_state=random_state, stratify=y_index_all
    )
    X_cal, X_test, y_cal, y_test = train_test_split(
        X_rest, y_rest, test_size=0.5, random_state=random_state + 1, stratify=y_rest
    )

    base = clone(estimator).fit(X_train, y_train)
    model_classes = np.asarray(base.classes_)
    if len(model_classes) != len(classes):
        raise ValueError("The fitted estimator did not retain every expected class")

    cal_scores, semantics = _scores_and_semantics(base, X_cal)
    if cal_scores.shape[0] != len(y_cal) or cal_scores.shape[1] != len(classes):
        raise ValueError("Calibration scores must have one column per class")
    temperature = _fit_temperature(cal_scores, y_cal)
    cal_nll_raw = _nll(cal_scores, y_cal, 1.0)
    cal_nll_fitted = _nll(cal_scores, y_cal, temperature)

    test_scores, _ = _scores_and_semantics(base, X_test)
    raw_probs = _softmax(test_scores)
    fitted_probs = _softmax(test_scores / temperature)
    raw = _side_metrics(y_test, raw_probs, classes, n_bins)
    fitted = _side_metrics(y_test, fitted_probs, classes, n_bins)

    return {
        "method": METHOD,
        "method_description": "Temperature scaling: softmax(scores / T) with a single T fit by NLL on the calibration split (golden-section search, deterministic).",
        "score_semantics": semantics,
        "temperature": float(temperature),
        "calibration_nll_raw": float(cal_nll_raw),
        "calibration_nll_fitted": float(cal_nll_fitted),
        "n_bins": n_bins,
        "n_classes": int(len(classes)),
        "classes": [int(c) for c in classes],
        "n_train": int(len(X_train)),
        "n_calibration": int(len(X_cal)),
        "n_test": int(len(X_test)),
        "raw": {key: raw[key] for key in ("log_loss", "brier", "accuracy", "macro_ovr_ece", "per_class_ece")},
        "fitted": {key: fitted[key] for key in ("log_loss", "brier", "accuracy", "macro_ovr_ece", "per_class_ece")},
        "raw_per_class_bins": raw["per_class_bins"],
        "fitted_per_class_bins": fitted["per_class_bins"],
        "log_loss_improvement": float(raw["log_loss"] - fitted["log_loss"]),
        "brier_improvement": float(raw["brier"] - fitted["brier"]),
        "feature_names": list(feature_names),
    }
