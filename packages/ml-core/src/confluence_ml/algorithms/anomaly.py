"""Bounded held-out anomaly-detection diagnostics (novelty semantics).

Detectors are fit on a clean training split only. The holdout mixes
untouched normal points with planted anomalies (seeded shifted copies of
training rows, labeled by construction), so precision/recall are measured
against known ground truth rather than assumed. Scores are negated
decision_function values (higher = more anomalous); the operating
threshold is the (1 - contamination) quantile of training scores, never
tuned on the holdout.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

MAX_SAMPLES = 2_000
MAX_FEATURES = 32
DETECTORS = ("isolation-forest", "lof", "one-class-svm")
DETECTOR_DESCRIPTIONS = {
    "isolation-forest": "Isolation Forest: anomalies isolate in fewer random splits (novelty mode).",
    "lof": "Local Outlier Factor with novelty=True: density deviation vs k neighbors learned on clean train.",
    "one-class-svm": "One-Class SVM (nu = contamination): boundary around the training majority.",
}


def _validate_detector(detector):
    if detector not in DETECTORS:
        raise ValueError(f"Unknown detector {detector!r}. Expected one of: {', '.join(DETECTORS)}")
    return detector


def _validate_bounded(name, value, low, high, integer=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not float(value).is_integer():
        raise ValueError(f"{name} must be an integer")
    if not low <= float(value) <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value) if integer else float(value)


def _build_detector(detector, contamination, random_state):
    if detector == "isolation-forest":
        return IsolationForest(
            n_estimators=200, contamination=contamination, random_state=random_state
        )
    if detector == "lof":
        return LocalOutlierFactor(n_neighbors=20, novelty=True, contamination=contamination)
    return OneClassSVM(nu=contamination, gamma="scale")


def held_out_anomaly_diagnostics(
    X: np.ndarray,
    feature_names: list[str],
    *,
    detector: str = "isolation-forest",
    contamination: float = 0.1,
    n_anomalies: int = 24,
    random_state: int = 42,
) -> dict:
    detector = _validate_detector(detector)
    contamination = _validate_bounded("Contamination", contamination, 0.01, 0.4)
    n_anomalies = _validate_bounded("Anomaly count", n_anomalies, 4, 200, integer=True)
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 80 or X.shape[0] > MAX_SAMPLES or X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Anomaly diagnostics need 80-{MAX_SAMPLES} rows and at most {MAX_FEATURES} features")
    if not np.all(np.isfinite(X)):
        raise ValueError("Feature matrix must contain only finite values")
    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature names must match the feature matrix width")

    rng = np.random.default_rng(random_state)
    order = rng.permutation(X.shape[0])
    n_train = int(0.7 * X.shape[0])
    train_idx, holdout_idx = order[:n_train], order[n_train:]
    X_train, X_holdout_normal = X[train_idx], X[holdout_idx]

    # Planted anomalies: seeded train rows shifted by ~3.5 per-feature std.
    std = X_train.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    source_rows = X_train[rng.integers(0, n_train, size=n_anomalies)]
    X_anomalies = source_rows + rng.normal(0.0, 3.5 * std, size=(n_anomalies, X.shape[1]))

    scaler = StandardScaler().fit(X_train)
    model = _build_detector(detector, contamination, random_state)
    model.fit(scaler.transform(X_train))

    def anomaly_scores(rows):
        return -np.asarray(model.decision_function(scaler.transform(rows)), dtype=float)

    train_scores = anomaly_scores(X_train)
    threshold = float(np.quantile(train_scores, 1.0 - contamination))

    normal_scores = anomaly_scores(X_holdout_normal)
    planted_scores = anomaly_scores(X_anomalies)
    scores = np.concatenate([normal_scores, planted_scores])
    labels = np.concatenate([
        np.zeros(len(normal_scores), dtype=int),
        np.ones(len(planted_scores), dtype=int),
    ])
    predicted = (scores >= threshold).astype(int)
    tp = int(((predicted == 1) & (labels == 1)).sum())
    fp = int(((predicted == 1) & (labels == 0)).sum())
    fn = int(((predicted == 0) & (labels == 1)).sum())
    tn = int(((predicted == 0) & (labels == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    rows = [
        {
            "index": int(i),
            "planted_anomaly": bool(labels[i]),
            "score": float(scores[i]),
            "predicted_anomaly": bool(predicted[i]),
        }
        for i in range(min(len(scores), 48))
    ]
    return {
        "detector": detector,
        "detector_description": DETECTOR_DESCRIPTIONS[detector],
        "contamination": contamination,
        "threshold": threshold,
        "score_semantics": (
            "Negated decision_function (higher = more anomalous). Detector fit on the clean "
            "training split only (novelty semantics); threshold is the (1-contamination) "
            "quantile of training scores. Holdout anomalies are planted shifted copies labeled by construction."
        ),
        "n_train": int(n_train),
        "n_holdout_normal": int(len(normal_scores)),
        "n_planted_anomalies": int(len(planted_scores)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "roc_auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
        "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "rows": rows,
        "feature_names": list(feature_names),
    }
