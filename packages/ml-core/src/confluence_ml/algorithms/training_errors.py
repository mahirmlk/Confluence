"""Training-set error inspection reused by FastAPI and the local Pyodide worker."""

from __future__ import annotations

import numpy as np

from confluence_ml.algorithms.classification import build_autopsy_classifier


def build_training_error_autopsy(
    algorithm: str,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str] | None = None,
    params: dict | None = None,
    max_cases: int = 20,
    neighbor_count: int = 3,
    estimator_factory=None,
) -> dict:
    """Fit once on the supplied rows and return actual training mistakes.

    This deliberately reports resubstitution errors on the same rows used to
    fit the estimator. It is an inspection view, not an estimate of
    generalization performance; held-out quality remains a separate run.
    """
    X = np.asarray(X, dtype=float)
    y_raw = np.asarray(y)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or not np.isfinite(X).all():
        raise ValueError("Training-error inspection requires a finite non-empty feature matrix.")
    if y_raw.ndim != 1 or len(y_raw) != len(X) or not np.isfinite(y_raw).all():
        raise ValueError("Training-error inspection requires one finite class label per row.")
    if not np.equal(y_raw, y_raw.astype(int)).all() or len(np.unique(y_raw)) < 2:
        raise ValueError("Training-error inspection requires at least two integer classes.")
    if not isinstance(max_cases, int) or not 1 <= max_cases <= 20:
        raise ValueError("Training-error inspection can return at most 20 cases.")
    if not isinstance(neighbor_count, int) or not 1 <= neighbor_count <= 10:
        raise ValueError("Training-error inspection can return at most 10 neighbors.")

    y = y_raw.astype(int)
    names = feature_names or [f"Feature {index + 1}" for index in range(X.shape[1])]
    if len(names) != X.shape[1]:
        raise ValueError("Feature names must match the training matrix columns.")
    model = (estimator_factory or build_autopsy_classifier)(algorithm, params)
    model.fit(X, y)
    predicted = np.asarray(model.predict(X), dtype=int)
    wrong = predicted != y
    correct_indices = np.flatnonzero(~wrong)
    wrong_indices = np.flatnonzero(wrong)
    has_probabilities = hasattr(model, "predict_proba")
    probability_matrix = model.predict_proba(X[wrong_indices]) if has_probabilities and len(wrong_indices) else None

    analyses = []
    for position, index in enumerate(wrong_indices[:max_cases]):
        point = X[index]
        expected = int(y[index])
        guess = int(predicted[index])
        probabilities = probability_matrix[position].tolist() if probability_matrix is not None else []
        nearest_correct = []
        if len(correct_indices):
            distances = np.linalg.norm(X[correct_indices] - point, axis=1)
            nearest = np.argsort(distances)[:min(neighbor_count, len(correct_indices))]
            for neighbor_index in nearest:
                source_index = int(correct_indices[neighbor_index])
                nearest_correct.append({
                    "index": source_index,
                    "distance": round(float(distances[neighbor_index]), 4),
                    "label": int(y[source_index]),
                    "features": [round(float(value), 4) for value in X[source_index, :5]],
                })

        decision_path = []
        if hasattr(model, "tree_"):
            tree = model.tree_
            node = 0
            while tree.children_left[node] != tree.children_right[node]:
                feature = int(tree.feature[node])
                threshold = float(tree.threshold[node])
                left = point[feature] <= threshold
                feature_name = names[feature] if feature < len(names) else f"f{feature}"
                decision_path.append(f"{feature_name} {'≤' if left else '>'} {threshold:.3f} → {'left' if left else 'right'}")
                node = tree.children_left[node] if left else tree.children_right[node]
            decision_path.append(f"Leaf → Class {guess}")

        confidence_gap = 0.0
        if probabilities and 0 <= expected < len(probabilities) and 0 <= guess < len(probabilities):
            confidence_gap = abs(probabilities[expected] - probabilities[guess])
        analyses.append({
            "index": int(index),
            "features": [round(float(value), 4) for value in point[:5]],
            "expected_class": expected,
            "predicted_class": guess,
            "probability": round(float(max(probabilities)), 4) if probabilities else 0,
            "class_probabilities": [round(float(value), 4) for value in probabilities],
            "decision_path": decision_path,
            "nearest_correct": nearest_correct,
            "confidence_gap": round(float(confidence_gap), 4),
        })

    return {
        "total_wrong": int(wrong.sum()),
        "total_samples": int(len(y)),
        "error_rate": round(float(wrong.mean()), 4),
        "analyses": analyses,
    }
