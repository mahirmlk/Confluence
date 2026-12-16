"""Exact interventional Shapley attributions for one held-out sample.

For a sample x and a background set B, the coalition value is
v(S) = mean over background rows b of f(merge(x_S, b_without_S)) — the
interventional (marginal) Shapley formulation. With <= 8 features every
coalition is enumerated exactly (2^8 = 256 coalitions), so the efficiency
identity sum(phi) = f(x) - v(empty) holds by construction and is asserted
in tests. This is genuine Shapley computation against the fitted model,
not a relabeled coefficient inspection: the output space (predicted
probability of class 1, or decision function when no probability exists),
the background cap, and the held-out semantics are all stated in the
result. Attribution describes the model's behavior; it does not prove
causation in the data-generating process.
"""

from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split

MAX_FEATURES = 8
MAX_BACKGROUND = 16
MAX_SAMPLES = 2_000


def _output_values(estimator, rows):
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(rows)
        classes = list(estimator.classes_)
        column = classes.index(1) if 1 in classes else proba.shape[1] - 1
        return np.asarray(proba[:, column], dtype=float), "predicted_probability_class_1"
    scores = np.asarray(estimator.decision_function(rows), dtype=float)
    return scores, "decision_function"


def exact_shapley_values(estimator, background: np.ndarray, sample: np.ndarray):
    """Exact interventional Shapley values of `sample` vs `background` rows."""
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
        values, semantics = _output_values(estimator, merged)
        return float(values.mean()), semantics

    values_by_mask = {}
    semantics = None
    for mask in range(1 << n_features):
        values_by_mask[mask], semantics = coalition_value(mask)

    shapley = np.zeros(n_features)
    for feature in range(n_features):
        bit = 1 << feature
        for mask, value in values_by_mask.items():
            if mask & bit:
                continue
            size = bin(mask).count("1")
            weight = factorial(size) * factorial(n_features - size - 1) / factorial(n_features)
            shapley[feature] += weight * (values_by_mask[mask | bit] - value)
    base_value = values_by_mask[0]
    full_value = values_by_mask[(1 << n_features) - 1]
    return shapley, base_value, full_value, semantics


def held_out_shapley_attribution(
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
    y = np.asarray(y).astype(int).ravel()
    if X.ndim != 2 or X.shape[0] != len(y) or X.shape[0] < 40 or X.shape[0] > MAX_SAMPLES:
        raise ValueError(f"SHAP diagnostics need 40-{MAX_SAMPLES} rows matching y")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Exact Shapley is bounded to at most {MAX_FEATURES} features; got {X.shape[1]}")
    if not np.all(np.isfinite(X)) or len(np.unique(y)) != 2:
        raise ValueError("SHAP diagnostics need finite features and exactly two classes")
    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature names must match the feature matrix width")
    if isinstance(background_size, bool) or not float(background_size).is_integer() or not 2 <= int(background_size) <= MAX_BACKGROUND:
        raise ValueError(f"Background size must be an integer between 2 and {MAX_BACKGROUND}")
    background_size = int(background_size)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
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

    shapley, base_value, full_value, semantics = exact_shapley_values(model, background, sample)
    predicted = int(model.predict(sample.reshape(1, -1))[0])
    efficiency_residual = float(full_value - base_value - shapley.sum())

    contributions = [
        {
            "feature": feature_names[j],
            "feature_index": int(j),
            "sample_value": float(sample[j]),
            "shapley_value": float(shapley[j]),
            "direction": "toward_class_1" if shapley[j] > 0 else "away_from_class_1" if shapley[j] < 0 else "neutral",
        }
        for j in range(X.shape[1])
    ]
    contributions.sort(key=lambda row: abs(row["shapley_value"]), reverse=True)
    return {
        "method": "exact_interventional_shapley",
        "method_description": (
            "All 2^n coalitions enumerated exactly. Coalition value = mean model output over background rows "
            "with coalition features replaced by the sample's values (interventional/marginal Shapley). "
            "Efficiency holds by construction: base + sum(shapley) = model output for the sample."
        ),
        "output_semantics": semantics,
        "base_value": float(base_value),
        "sample_output": float(full_value),
        "predicted_class": predicted,
        "actual_class": int(y_test[int(sample_index)]),
        "sample_index": int(sample_index),
        "correct": bool(predicted == int(y_test[int(sample_index)])),
        "contributions": contributions,
        "background_size": int(len(background)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "efficiency_residual": efficiency_residual,
        "limitations": [
            "Interventional Shapley against a capped background (seeded training rows); correlated features share credit by the coalition formula, which is a modeling convention, not a causal claim.",
            "Attribution explains this fitted model's output for one held-out sample; it does not prove why the data was generated or what would happen under intervention in the world.",
            "Exact enumeration bounds this diagnostic to at most 8 features.",
        ],
        "feature_names": list(feature_names),
    }
