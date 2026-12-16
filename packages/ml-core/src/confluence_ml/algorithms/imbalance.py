"""Bounded held-out class-imbalance diagnostics for binary classifiers.

Prevalence adjustment and resampling are applied to the training split
only; the stratified holdout is never resampled, so its prevalence stays
at the original rate and threshold metrics remain honest evaluations.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split


MAX_SAMPLES = 1_000
MAX_FEATURES = 32
RESAMPLING_STRATEGIES = ("none", "undersample-majority", "oversample-minority")
SWEEP_THRESHOLDS = tuple(round(0.1 * step, 10) for step in range(1, 10))


def _validate_weights(name, value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if not 0.1 <= float(value) <= 100:
        raise ValueError(f"{name} must be between 0.1 and 100")
    return float(value)


def _metrics_at_threshold(y_true, scores, threshold, cost_fp, cost_fn, semantics):
    if semantics == "predicted_probability_class_1":
        predicted = (np.asarray(scores) >= threshold).astype(int)
    else:
        predicted = np.asarray(scores).astype(int)
    precision = precision_score(y_true, predicted, zero_division=0)
    recall = recall_score(y_true, predicted, zero_division=0)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "cost_total": float(fp * cost_fp + fn * cost_fn),
        "cost_per_sample": float((fp * cost_fp + fn * cost_fn) / len(y_true)),
    }


def held_out_imbalance_diagnostics(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    target_prevalence: float = 0.5,
    resampling: str = "none",
    class_weight=None,
    threshold: float = 0.5,
    cost_false_positive: float = 1.0,
    cost_false_negative: float = 1.0,
    random_state: int = 42,
) -> dict:
    """Fit on a prevalence-adjusted training split; evaluate on untouched holdout.

    Returns metrics at the requested threshold, a threshold sweep, PR/ROC
    areas when probabilities exist, a cost matrix summary, and a no-adjustment
    baseline fitted the same way at threshold 0.5.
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
        raise ValueError(f"Imbalance diagnostics are limited to {MAX_SAMPLES} samples")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Imbalance diagnostics are limited to {MAX_FEATURES} features")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    classes, class_counts = np.unique(y_numeric, return_counts=True)
    if len(classes) != 2 or set(classes.tolist()) != {0.0, 1.0}:
        raise ValueError("Imbalance diagnostics require exactly the two classes 0 and 1")
    if int(class_counts.min()) < 3:
        raise ValueError("Each class needs at least three samples for a held-out split")
    if not isinstance(target_prevalence, (int, float)) or isinstance(target_prevalence, bool) or not np.isfinite(target_prevalence) or not 0.05 <= float(target_prevalence) <= 0.95:
        raise ValueError("target_prevalence must be between 0.05 and 0.95")
    if resampling not in RESAMPLING_STRATEGIES:
        raise ValueError(f"resampling must be one of {', '.join(RESAMPLING_STRATEGIES)}")
    if class_weight not in (None, "balanced"):
        raise ValueError("class_weight must be None or 'balanced'")
    if not isinstance(threshold, (int, float)) or isinstance(threshold, bool) or not np.isfinite(threshold) or not 0.05 <= float(threshold) <= 0.95:
        raise ValueError("threshold must be between 0.05 and 0.95")
    cost_fp = _validate_weights("cost_false_positive", cost_false_positive)
    cost_fn = _validate_weights("cost_false_negative", cost_false_negative)
    if not isinstance(random_state, int) or isinstance(random_state, bool) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2^32-1")

    X_train, X_test, y_train_raw, y_test_raw = train_test_split(
        X, y_numeric, test_size=0.25, random_state=random_state, stratify=y_numeric
    )
    y_train = y_train_raw.astype(int)
    y_test = y_test_raw.astype(int)
    original_train_prevalence = float(np.mean(y_train == 1))

    rng = np.random.default_rng(random_state)
    positive_idx = np.where(y_train == 1)[0]
    negative_idx = np.where(y_train == 0)[0]
    adjusted_idx = np.arange(len(y_train))
    target = float(target_prevalence)
    if resampling == "undersample-majority":
        if target < original_train_prevalence:
            keep_positive = min(len(positive_idx), int(round(len(negative_idx) * target / (1 - target))))
            if keep_positive < len(positive_idx):
                kept = np.sort(rng.choice(positive_idx, size=keep_positive, replace=False))
                adjusted_idx = np.sort(np.concatenate([kept, negative_idx]))
        elif target > original_train_prevalence:
            keep_negative = min(len(negative_idx), int(round(len(positive_idx) * (1 - target) / target)))
            if keep_negative < len(negative_idx):
                kept = np.sort(rng.choice(negative_idx, size=keep_negative, replace=False))
                adjusted_idx = np.sort(np.concatenate([positive_idx, kept]))
    elif resampling == "oversample-minority":
        if target < original_train_prevalence:
            needed_negative = int(round(len(positive_idx) * (1 - target) / target))
            if needed_negative > len(negative_idx):
                extra = rng.choice(negative_idx, size=needed_negative - len(negative_idx), replace=True)
                adjusted_idx = np.concatenate([np.arange(len(y_train)), extra])
        elif target > original_train_prevalence:
            needed_positive = int(round(len(negative_idx) * target / (1 - target)))
            if needed_positive > len(positive_idx):
                extra = rng.choice(positive_idx, size=needed_positive - len(positive_idx), replace=True)
                adjusted_idx = np.concatenate([np.arange(len(y_train)), extra])

    X_adj = X_train[adjusted_idx]
    y_adj = y_train[adjusted_idx]
    adjusted_prevalence = float(np.mean(y_adj == 1)) if len(y_adj) else 0.0

    def _fit_and_score(fit_X, fit_y, use_class_weight):
        model = clone(estimator)
        if use_class_weight:
            params = model.get_params()
            if "class_weight" not in params:
                raise ValueError(f"{type(model).__name__} does not accept a class_weight parameter")
            model.set_params(class_weight="balanced")
        model.fit(fit_X, fit_y)
        model_classes = np.asarray(model.classes_)
        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba(X_test)
            class_index = int(np.where(model_classes == 1)[0][0])
            scores = probabilities[:, class_index]
            semantics = "predicted_probability_class_1"
        else:
            scores = model.predict(X_test).astype(float)
            semantics = "predicted_labels"
        return model, scores, semantics

    _, scores, semantics = _fit_and_score(X_adj, y_adj, class_weight == "balanced")
    _, baseline_scores, baseline_semantics = _fit_and_score(X_train, y_train, False)

    metrics = _metrics_at_threshold(y_test, scores, float(threshold), cost_fp, cost_fn, semantics)
    sweep = [
        _metrics_at_threshold(y_test, scores, swept, cost_fp, cost_fn, semantics)
        for swept in SWEEP_THRESHOLDS
    ] if semantics == "predicted_probability_class_1" else []

    pr_auc = None
    roc_auc = None
    if semantics == "predicted_probability_class_1" and len(np.unique(y_test)) == 2:
        pr_auc = float(average_precision_score(y_test, scores))
        roc_auc = float(roc_auc_score(y_test, scores))

    baseline_metrics = _metrics_at_threshold(
        y_test,
        baseline_scores,
        0.5,
        cost_fp,
        cost_fn,
        baseline_semantics,
    )

    return {
        "target_prevalence": float(target_prevalence),
        "original_train_prevalence": original_train_prevalence,
        "adjusted_train_prevalence": adjusted_prevalence,
        "resampling": resampling,
        "class_weight": class_weight,
        "threshold": float(threshold),
        "score_semantics": semantics,
        "n_train_original": int(len(y_train)),
        "n_train_adjusted": int(len(y_adj)),
        "train_class_counts_adjusted": {
            "0": int(np.sum(y_adj == 0)),
            "1": int(np.sum(y_adj == 1)),
        },
        "n_test": int(len(y_test)),
        "test_prevalence": float(np.mean(y_test == 1)),
        "test_fraction": 0.25,
        "split": "stratified train_test_split; prevalence/resampling/class_weight applied to training rows only; holdout untouched",
        "metrics_at_threshold": metrics,
        "threshold_sweep": sweep,
        "pr_auc_average_precision": pr_auc,
        "roc_auc": roc_auc,
        "cost_matrix": {
            "cost_false_positive": cost_fp,
            "cost_false_negative": cost_fn,
            "note": "cost_total = FP*cost_false_positive + FN*cost_false_negative on the untouched holdout",
        },
        "baseline": {
            "description": "same estimator, original training rows, no class_weight, threshold 0.5",
            "score_semantics": baseline_semantics,
            "metrics": baseline_metrics,
        },
        "random_state": random_state,
        "limitations": [
            "Resampling and prevalence changes apply to training rows only; the holdout keeps its original prevalence, so probabilities may be miscalibrated for the adjusted prior.",
            "Choosing a threshold by inspecting this holdout sweep is descriptive; tuning the threshold on the same holdout and reporting it as validation would leak.",
            "Duplicated minority rows (oversampling) add no new information and can overfit those specific rows.",
            *([
                "This estimator exposes no predict_proba; threshold metrics use predicted labels at 0.5 and PR/ROC areas are unavailable."
            ] if semantics != "predicted_probability_class_1" else []),
        ],
    }
