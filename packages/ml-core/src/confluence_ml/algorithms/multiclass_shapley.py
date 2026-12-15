"""Exact interventional Shapley attributions for multiclass models.

The binary SHAP module attributes one scalar output (class-1
probability or decision score). This is its multiclass counterpart:
the coalition value is the full per-class output vector (predicted
probabilities when available, else decision-function scores), every
coalition of at most 8 features is enumerated exactly (2^8 = 256),
and Shapley values are computed per class. Efficiency therefore
holds per class by construction: base_c + sum(phi_c) = output_c for
every class c, asserted in tests. Attribution describes the fitted
model's behavior for one held-out sample; it does not prove
causation in the data-generating process.
"""

from __future__ import annotations

from math import factorial

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split

MAX_FEATURES = 8
MAX_BACKGROUND = 16
MAX_SAMPLES = 2_000


def _output_matrix(estimator, rows):
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(rows), dtype=float)
        if proba.ndim == 2 and np.all(np.isfinite(proba)):
            return proba, "predicted_probability_per_class"
    scores = np.asarray(estimator.decision_function(rows), dtype=float)
    if scores.ndim != 2 or not np.all(np.isfinite(scores)):
        raise ValueError("Multiclass SHAP requires per-class probability or decision-function outputs")
    return scores, "decision_function_per_class"


def exact_multiclass_shapley_values(estimator, background: np.ndarray, sample: np.ndarray):
    """Exact per-class interventional Shapley values of `sample` vs `background` rows."""
    background = np.asarray(background, dtype=float)
    sample = np.asarray(sample, dtype=float).ravel()
    n_features = sample.shape[0]
    if background.ndim != 2 or background.shape[1] != n_features or len(background) == 0:
        raise ValueError("Background must be a non-empty matrix matching the sample width")
    if n_features < 1 or n_features > MAX_FEATURES:
        raise ValueError(f"Exact Shapley is bounded to at most {MAX_FEATURES} features")

    def coalition_value(mask):
        merged = background.copy()
        chosen = [j for j in range(n_features) if mask & (1 << j)]
        if chosen:
            merged[:, chosen] = sample[chosen]
        values, semantics = _output_matrix(estimator, merged)
        return values.mean(axis=0), semantics

    values_by_mask = {}
    semantics = None
    for mask in range(1 << n_features):
        values_by_mask[mask], semantics = coalition_value(mask)

    n_classes = len(values_by_mask[0])
    shapley = np.zeros((n_features, n_classes))
    for feature in range(n_features):
        bit = 1 << feature
        for mask, value in values_by_mask.items():
            if mask & bit:
                continue
            size = bin(mask).count("1")
            weight = factorial(size) * factorial(n_features - size - 1) / factorial(n_features)
            shapley[feature] += weight * (values_by_mask[mask | bit] - value)
    base_values = values_by_mask[0]
    full_values = values_by_mask[(1 << n_features) - 1]
    return shapley, base_values, full_values, semantics


def held_out_multiclass_shapley_attribution(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    sample_index: int = 0,
    background_size: int = 16,
    random_state: int = 42,
) -> dict:
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).ravel()
    if X.ndim != 2 or X.shape[0] != len(y) or X.shape[0] < 120 or X.shape[0] > MAX_SAMPLES:
        raise ValueError(f"Multiclass SHAP diagnostics need 120-{MAX_SAMPLES} rows matching y")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Exact Shapley is bounded to at most {MAX_FEATURES} features; got {X.shape[1]}")
    classes, counts = np.unique(y, return_counts=True)
    if len(classes) < 3 or int(counts.min()) < 20:
        raise ValueError("Multiclass SHAP diagnostics need at least three classes with at least 20 rows each")
    if not np.all(np.isfinite(X)):
        raise ValueError("Multiclass SHAP diagnostics need finite features")
    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature names must match the feature matrix width")
    if isinstance(background_size, bool) or not float(background_size).is_integer() or not 2 <= int(background_size) <= MAX_BACKGROUND:
        raise ValueError(f"Background size must be an integer between 2 and {MAX_BACKGROUND}")
    background_size = int(background_size)

    # Remap labels to 0..K-1 by sorted class order for stratified split parity.
    remap = {v: i for i, v in enumerate(classes)}
    try:
        y_index = np.array([remap[v] for v in y], dtype=int)
    except KeyError:
        y_index = np.searchsorted(classes, y).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_index, test_size=0.25, random_state=random_state, stratify=y_index
    )
    model = clone(estimator).fit(X_train, y_train)
    if not isinstance(sample_index, (int, np.integer)) or isinstance(sample_index, bool):
        raise ValueError("Sample index must be an integer")
    if not 0 <= int(sample_index) < len(X_test):
        raise ValueError(f"Sample index must be inside the holdout (0..{len(X_test) - 1})")
    sample = X_test[int(sample_index)]

    rng = np.random.default_rng(random_state)
    background_idx = rng.choice(len(X_train), size=min(background_size, len(X_train)), replace=False)
    background = X_train[background_idx]

    shapley, base_values, full_values, semantics = exact_multiclass_shapley_values(model, background, sample)
    predicted_index = int(np.argmax(full_values))
    predicted_label = classes[predicted_index]
    actual_label = classes[int(y_test[int(sample_index)])]
    residuals = [
        float(full_values[c] - base_values[c] - shapley[:, c].sum())
        for c in range(len(classes))
    ]

    per_class_contributions = []
    for c in range(len(classes)):
        rows = [
            {
                "feature": feature_names[j],
                "feature_index": int(j),
                "sample_value": float(sample[j]),
                "shapley_value": float(shapley[j, c]),
                "direction": f"toward_class_{classes[c]}" if shapley[j, c] > 0 else f"away_from_class_{classes[c]}" if shapley[j, c] < 0 else "neutral",
            }
            for j in range(X.shape[1])
        ]
        rows.sort(key=lambda row: abs(row["shapley_value"]), reverse=True)
        per_class_contributions.append(rows)

    return {
        "method": "exact_interventional_shapley_multiclass",
        "method_description": (
            "All 2^n coalitions enumerated exactly. Coalition value = mean per-class model output over background rows "
            "with coalition features replaced by the sample's values (interventional/marginal Shapley), computed per class. "
            "Efficiency holds per class by construction: base_c + sum(phi_c) = output_c."
        ),
        "output_semantics": semantics,
        "classes": [int(c) for c in classes],
        "base_values": [float(v) for v in base_values],
        "sample_outputs": [float(v) for v in full_values],
        "predicted_class": int(predicted_label),
        "actual_class": int(actual_label),
        "sample_index": int(sample_index),
        "correct": bool(predicted_label == actual_label),
        "per_class_contributions": per_class_contributions,
        "background_size": int(len(background)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "efficiency_residuals": residuals,
        "limitations": [
            "Interventional Shapley against a capped background (seeded training rows); correlated features share credit by the coalition formula, which is a modeling convention, not a causal claim.",
            "Attributions explain this fitted model's per-class outputs for one held-out sample; they do not prove why the data was generated or what would happen under intervention in the world.",
            "Exact enumeration bounds this diagnostic to at most 8 features.",
        ],
        "feature_names": list(feature_names),
    }
