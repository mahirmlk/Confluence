"""Held-out failure inspection for classification experiments.

This module is intentionally free of HTTP and FastAPI dependencies so the same
scientific evidence can be reused by a browser worker later. The first slice
runs through the server API; it does not replace the existing wrong-prediction
explorer, which reports training-set errors.
"""

from __future__ import annotations

import datetime as _dt
import platform
from typing import Any

import numpy as np
import sklearn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

MAX_SAMPLES = 1_000
MAX_FEATURES = 32
MAX_CASES = 20
MAX_NEIGHBORS = 10
MIN_TEST_FRACTION = 0.1
MAX_TEST_FRACTION = 0.5

# Bounded single-parameter follow-up tests for the first autopsy slice. Each
# entry is (parameter name, default value, minimum, maximum, kind, step).
_FOLLOW_UP_TESTS: dict[str, tuple[str, float, float, float, str, float]] = {
    "knn": ("n_neighbors", 5.0, 1.0, 30.0, "integer", 2.0),
    "decision-tree": ("max_depth", 5.0, 1.0, 20.0, "integer", 2.0),
    "random-forest": ("n_estimators", 100.0, 1.0, 200.0, "integer", 50.0),
    "logistic-regression": ("C", 1.0, 0.01, 100.0, "positive", 0.0),
    "rbf-svm": ("C", 1.0, 0.01, 100.0, "positive", 0.0),
    "linear-svm": ("C", 1.0, 0.01, 100.0, "positive", 0.0),
    "poly-svm": ("C", 1.0, 0.01, 100.0, "positive", 0.0),
    "gaussian-nb": ("var_smoothing", 1e-9, 1e-9, 0.1, "positive", 0.0),
}

_FOLLOW_UP_RATIONALES = {
    "knn": (
        "Change the neighborhood size to test whether the error comes from local "
        "noise or from a neighborhood that is too broad."
    ),
    "decision-tree": (
        "Change the maximum tree depth to test whether the fitted boundary is too "
        "coarse or too specific to the training rows."
    ),
    "random-forest": (
        "Increase the number of trees to test whether the ensemble prediction is "
        "unstable with fewer trees."
    ),
    "logistic-regression": (
        "Change the regularization strength to test whether the linear boundary is "
        "over- or under-constrained."
    ),
    "rbf-svm": (
        "Change C to test whether the margin is too soft or too strict for this "
        "held-out sample."
    ),
    "linear-svm": (
        "Change C to test whether the linear margin is too soft or too strict for "
        "this held-out sample."
    ),
    "poly-svm": (
        "Change C to test whether the polynomial margin is too soft or too strict "
        "for this held-out sample."
    ),
    "gaussian-nb": (
        "Change the variance smoothing to test whether the Gaussian likelihood is "
        "over- or under-smoothed."
    ),
}


def _rounded(value: float, digits: int = 6) -> float:
    return round(float(value), digits)


def _validate_inputs(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    test_fraction: float,
    random_state: int,
    max_cases: int,
    neighbor_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or not len(X) or not X.shape[1]:
        raise ValueError("X must be a non-empty two-dimensional feature matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one target for each row in X")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric values")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Model autopsy requires integer class labels")
    try:
        finite_targets = np.isfinite(y.astype(np.float64))
    except (TypeError, ValueError):
        raise ValueError("y must contain finite numeric class labels") from None
    if not finite_targets.all():
        raise ValueError("y must contain finite numeric class labels")
    if len(X) > MAX_SAMPLES:
        raise ValueError(f"Model autopsy is limited to {MAX_SAMPLES} samples")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Model autopsy is limited to {MAX_FEATURES} features")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    if not isinstance(test_fraction, (int, float)) or not (
        MIN_TEST_FRACTION <= float(test_fraction) <= MAX_TEST_FRACTION
    ):
        raise ValueError(
            f"test_fraction must be between {MIN_TEST_FRACTION} and {MAX_TEST_FRACTION}"
        )
    if not isinstance(random_state, int) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2^32-1")
    if not isinstance(max_cases, int) or not 1 <= max_cases <= MAX_CASES:
        raise ValueError(f"max_cases must be between 1 and {MAX_CASES}")
    if not isinstance(neighbor_count, int) or not 1 <= neighbor_count <= MAX_NEIGHBORS:
        raise ValueError(f"neighbor_count must be between 1 and {MAX_NEIGHBORS}")

    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Model autopsy requires at least two classes")
    if int(class_counts.min()) < 2:
        raise ValueError("Each class needs at least two samples for a held-out split")
    test_rows = int(np.ceil(float(test_fraction) * len(y)))
    if test_rows < len(classes):
        raise ValueError(
            "At least one held-out row per class is required; increase n_samples"
        )
    if len(y) - test_rows < len(classes):
        raise ValueError(
            "At least one training row per class is required; increase n_samples"
        )
    return X, y


def _class_probabilities(
    estimator: Any,
    point: np.ndarray,
    classes: np.ndarray,
    predicted_class: int,
) -> tuple[list[dict[str, Any]], float | None]:
    if not hasattr(estimator, "predict_proba"):
        return [], None
    try:
        probabilities = np.asarray(
            estimator.predict_proba(point.reshape(1, -1))[0], dtype=np.float64
        )
    except Exception:
        return [], None
    if probabilities.ndim != 1 or len(probabilities) != len(classes):
        return [], None
    predicted_positions = np.flatnonzero(classes == predicted_class)
    if len(predicted_positions) != 1:
        return [], None
    predicted_index = int(predicted_positions[0])
    return (
        [
            {
                "class_label": int(classes[index]),
                "probability": _rounded(probabilities[index]),
            }
            for index in range(len(classes))
        ],
        _rounded(probabilities[predicted_index]),
    )


def _final_estimator(estimator: Any) -> Any:
    steps = getattr(estimator, "steps", None)
    return steps[-1][1] if steps and len(steps) >= 2 else estimator


def _model_and_transformed_point(
    estimator: Any, point: np.ndarray
) -> tuple[Any, np.ndarray]:
    """Expose a final sklearn estimator and transform a point through its pipeline.

    Autopsy normally receives a bare estimator. Local uploaded-data experiments
    use a Pipeline so fitted preprocessing stays inside the training split.
    """
    steps = getattr(estimator, "steps", None)
    if not steps or len(steps) < 2:
        return estimator, np.asarray(point)
    transformed = estimator[:-1].transform(np.asarray(point).reshape(1, -1))[0]
    return _final_estimator(estimator), np.asarray(transformed)


def _decision_path(
    estimator: Any, point: np.ndarray, feature_names: list[str]
) -> list[str]:
    uses_pipeline = bool(getattr(estimator, "steps", None))
    estimator, point = _model_and_transformed_point(estimator, point)
    tree = getattr(estimator, "tree_", None)
    if tree is None:
        return []
    classes = np.asarray(getattr(estimator, "classes_", []))
    node = 0
    steps: list[str] = []
    while tree.children_left[node] != tree.children_right[node]:
        feature = int(tree.feature[node])
        threshold = float(tree.threshold[node])
        name = feature_names[feature] if feature < len(feature_names) else f"f{feature}"
        if uses_pipeline:
            name = f"{name} (training-fold scaled)"
        direction = "left" if point[feature] <= threshold else "right"
        steps.append(
            f"{name} {'≤' if direction == 'left' else '>'} {threshold:.4f} → {direction}"
        )
        node = (
            tree.children_left[node] if direction == "left" else tree.children_right[node]
        )
    leaf_index = int(np.argmax(tree.value[node][0]))
    leaf_class = int(classes[leaf_index]) if leaf_index < len(classes) else leaf_index
    steps.append(f"Leaf → Class {leaf_class}")
    return steps


def _effective_hyperparameters(
    algorithm: str, estimator: Any, requested: dict[str, Any]
) -> dict[str, Any]:
    """Record the values the fitted estimator actually used.

    The request may contain values that a factory clamps or ignores. Proposed
    follow-up tests must start from the fitted value, not from an unapplied
    request value.
    """
    estimator = _final_estimator(estimator)
    effective = dict(requested)
    if algorithm == "knn":
        effective["n_neighbors"] = int(
            getattr(estimator, "n_neighbors", requested.get("n_neighbors", 5))
        )
    elif algorithm == "decision-tree":
        max_depth = getattr(estimator, "max_depth", None)
        if max_depth is not None:
            effective["max_depth"] = int(max_depth)
    elif algorithm == "random-forest":
        effective["n_estimators"] = int(
            getattr(estimator, "n_estimators", requested.get("n_estimators", 100))
        )
    elif algorithm in {
        "logistic-regression",
        "rbf-svm",
        "linear-svm",
        "poly-svm",
    }:
        if hasattr(estimator, "C"):
            effective["C"] = float(estimator.C)
    elif algorithm == "gaussian-nb" and hasattr(estimator, "var_smoothing"):
        effective["var_smoothing"] = float(estimator.var_smoothing)
    return effective


def _linear_contributions(
    estimator: Any, point: np.ndarray, predicted_class: int, feature_names: list[str]
) -> list[dict[str, Any]]:
    estimator, point = _model_and_transformed_point(estimator, point)
    coefficients = getattr(estimator, "coef_", None)
    if coefficients is None:
        return []
    coefficients = np.asarray(coefficients, dtype=np.float64)
    classes = np.asarray(getattr(estimator, "classes_", []))
    if coefficients.ndim == 1:
        row = coefficients
        direction = 1.0
        if len(classes) == 2 and predicted_class == int(classes[0]):
            direction = -1.0
    elif coefficients.ndim == 2:
        if len(classes) == 2 and coefficients.shape[0] == 1:
            row = coefficients[0]
            direction = 1.0 if predicted_class == int(classes[1]) else -1.0
        else:
            try:
                class_index = int(np.where(classes == predicted_class)[0][0])
            except (IndexError, ValueError):
                return []
            if class_index >= coefficients.shape[0]:
                return []
            row = coefficients[class_index]
            direction = 1.0
    else:
        return []
    if len(row) != len(point):
        return []
    contributions = direction * row * point
    order = np.argsort(-np.abs(contributions))
    return [
        {
            "feature": feature_names[int(index)],
            "feature_index": int(index),
            "contribution": _rounded(contributions[int(index)]),
        }
        for index in order
    ]


def _neighbor_vote(
    estimator: Any, point: np.ndarray, y_train: np.ndarray
) -> dict[str, Any] | None:
    estimator, point = _model_and_transformed_point(estimator, point)
    if not hasattr(estimator, "kneighbors"):
        return None
    try:
        k = int(getattr(estimator, "n_neighbors", 0))
        if k < 1:
            return None
        distances, indices = estimator.kneighbors(
            point.reshape(1, -1), n_neighbors=min(k, len(y_train))
        )
    except Exception:
        return None
    labels = np.asarray(y_train)[indices[0]]
    counts: dict[int, int] = {}
    for label in labels:
        counts[int(label)] = counts.get(int(label), 0) + 1
    return {
        "k": int(len(labels)),
        "distances": [_rounded(value) for value in distances[0]],
        "votes": [
            {"class_label": label, "count": count}
            for label, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        ],
    }


def _nearest_training_examples(
    X_train: np.ndarray,
    y_train: np.ndarray,
    train_indices: np.ndarray,
    point: np.ndarray,
    feature_names: list[str],
    neighbor_count: int,
) -> list[dict[str, Any]]:
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)
    distances = np.linalg.norm((X_train - mean) / std - (point - mean) / std, axis=1)
    order = np.argsort(distances)[: min(neighbor_count, len(X_train))]
    return [
        {
            "sample_id": int(train_indices[int(index)]),
            "label": int(y_train[int(index)]),
            "distance": _rounded(distances[int(index)]),
            "features": [
                {
                    "name": feature_names[feature_index],
                    "value": _rounded(point_feature),
                }
                for feature_index, point_feature in enumerate(X_train[int(index)])
            ],
        }
        for index in order
    ]


def _proposed_test(
    algorithm: str,
    hyperparameters: dict[str, Any],
    *,
    extrapolated: bool,
    prefer_lower: bool = False,
) -> tuple[dict[str, Any] | None, str | None]:
    if extrapolated:
        return None, (
            "This sample lies outside the training range for at least one feature. "
            "Changing a hyperparameter does not add training coverage, so no bounded "
            "single-parameter test is proposed."
        )
    specification = _FOLLOW_UP_TESTS.get(algorithm)
    if specification is None:
        return None, (
            "No bounded single-parameter follow-up test is defined for this "
            "algorithm in the first autopsy slice."
        )
    parameter, default, minimum, maximum, kind, step = specification
    raw_value = hyperparameters.get(parameter, default)
    try:
        value = float(raw_value)
    except (TypeError, ValueError):
        value = default
    value = min(max(value, minimum), maximum)
    if kind == "integer":
        value = float(round(value))
        step = max(1.0, float(round(step)))
        lower, upper = value - step, value + step
        candidates = (lower, upper) if prefer_lower else (upper, lower)
        candidate = next(
            (
                option
                for option in candidates
                if minimum <= option <= maximum and option != value
            ),
            None,
        )
        if candidate is not None:
            candidate = float(round(candidate))
    else:
        higher, lower = value * 10.0, value / 10.0
        candidates = (lower, higher) if prefer_lower else (higher, lower)
        candidate = next(
            (
                option
                for option in candidates
                if minimum <= option <= maximum and option != value
            ),
            None,
        )
    if candidate is None:
        return None, "No bounded alternative value is available for this configuration."
    candidate_hyperparameters = dict(hyperparameters)
    candidate_hyperparameters[parameter] = (
        int(candidate) if kind == "integer" else _rounded(candidate, 9)
    )
    return (
        {
            "id": f"{algorithm}:{parameter}",
            "description": (
                f"Rerun the same split with {parameter}={candidate_hyperparameters[parameter]} "
                f"instead of {value:g}."
            ),
            "parameter": parameter,
            "baseline_value": int(value) if kind == "integer" else _rounded(value, 9),
            "candidate_value": candidate_hyperparameters[parameter],
            "candidate_hyperparameters": candidate_hyperparameters,
            "rationale": _FOLLOW_UP_RATIONALES.get(
                algorithm,
                "Change one bounded parameter and rerun on the same split to compare evidence.",
            ),
            "limitations": [
                "The follow-up is a new run on the same split; it does not prove the parameter caused the error.",
                "A single split and seed do not establish general model superiority.",
            ],
        },
        None,
    )


def _hypotheses(
    *,
    sample_id: int,
    expected_class: int,
    predicted_class: int,
    predicted_probability: float | None,
    true_class_probability: float | None,
    margin: float | None,
    neighbors: list[dict[str, Any]],
    decision_path: list[str],
    outside_features: list[str],
) -> list[dict[str, Any]]:
    hypotheses: list[dict[str, Any]] = []

    if margin is not None and abs(margin) <= 0.15:
        hypotheses.append(
            {
                "statement": (
                    "The predicted and recorded classes receive close model scores."
                ),
                "basis": "Measured class-score margin",
                "evidence": [
                    f"predicted-class score {predicted_probability:.3f}, "
                    f"true-class score {true_class_probability:.3f}, "
                    f"margin {margin:.3f}"
                ],
                "status": "possible explanation",
            }
        )

    if neighbors:
        predicted_neighbors = sum(
            1 for neighbor in neighbors if neighbor["label"] == predicted_class
        )
        if predicted_neighbors * 2 > len(neighbors):
            hypotheses.append(
                {
                    "statement": (
                        "The nearest training examples are mostly from the predicted class."
                    ),
                    "basis": "Nearest training examples in standardized feature space",
                    "evidence": [
                        f"{predicted_neighbors} of {len(neighbors)} displayed neighbors "
                        f"have class {predicted_class}",
                        "Neighbor labels: "
                        + ", ".join(
                            f"#{neighbor['sample_id']}→{neighbor['label']}"
                            for neighbor in neighbors
                        ),
                    ],
                    "status": "possible explanation",
                }
            )

    if decision_path:
        hypotheses.append(
            {
                "statement": "The feature values follow a tree rule path that ends in the predicted class.",
                "basis": "Decision path from the fitted tree",
                "evidence": decision_path,
                "status": "possible explanation",
            }
        )

    if outside_features:
        hypotheses.append(
            {
                "statement": (
                    "At least one feature lies outside the training range, so the "
                    "prediction is an extrapolation."
                ),
                "basis": "Training-set feature ranges",
                "evidence": [
                    f"{name} is outside its training range" for name in outside_features
                ],
                "status": "possible explanation",
            }
        )

    if predicted_probability is not None and predicted_probability < 0.6:
        hypotheses.append(
            {
                "statement": "The model score for the predicted class is low.",
                "basis": "Raw predict_proba output",
                "evidence": [
                    f"predicted-class score {predicted_probability:.3f} is below 0.600"
                ],
                "status": "possible explanation",
            }
        )

    if not hypotheses:
        hypotheses.append(
            {
                "statement": (
                    "No deterministic hypothesis rule isolated a single measured factor."
                ),
                "basis": "Rule-based evidence review",
                "evidence": [
                    f"sample #{sample_id}: expected class {expected_class}, "
                    f"predicted class {predicted_class}"
                ],
                "status": "possible explanation",
            }
        )
    return hypotheses


def build_failure_autopsy(
    estimator: Any,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    algorithm: str,
    hyperparameters: dict[str, Any],
    dataset_name: str,
    noise: float,
    n_samples: int,
    requested_n_samples: int | None = None,
    test_fraction: float = 0.25,
    random_state: int = 42,
    max_cases: int = 10,
    neighbor_count: int = 3,
    engine: str = "Python scientific core",
) -> dict[str, Any]:
    """Fit on a stratified training split and inspect held-out failures.

    The estimator is fitted only on the training rows. Failure cases, metrics,
    neighbors, and proposed follow-up tests are measured or bounded from that
    fitted model; hypotheses are explicitly labeled as possible explanations.
    """
    X, y = _validate_inputs(
        X,
        y,
        feature_names,
        test_fraction=test_fraction,
        random_state=random_state,
        max_cases=max_cases,
        neighbor_count=neighbor_count,
    )
    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices,
        test_size=float(test_fraction),
        random_state=random_state,
        stratify=y,
    )
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    estimator.fit(X_train, y_train)
    y_pred = np.asarray(estimator.predict(X_test))
    classes = np.asarray(getattr(estimator, "classes_", np.unique(y_train)))
    if not np.issubdtype(classes.dtype, np.integer):
        raise ValueError("Model autopsy requires integer class labels")
    if not np.issubdtype(y_pred.dtype, np.integer):
        raise ValueError("Model autopsy requires integer predicted labels")
    effective_hyperparameters = _effective_hyperparameters(
        algorithm, estimator, hyperparameters
    )

    accuracy = float(accuracy_score(y_test, y_pred))
    balanced = float(balanced_accuracy_score(y_test, y_pred))
    precision, recall, f1, support = precision_recall_fscore_support(
        y_test, y_pred, labels=classes, zero_division=0
    )
    matrix = confusion_matrix(y_test, y_pred, labels=classes)

    wrong_positions = np.where(y_pred != y_test)[0]
    failure_count = int(len(wrong_positions))
    selected_positions = wrong_positions[:max_cases]

    # Keep the full, ordered held-out ledger for case-level evaluation. This is
    # deliberately limited to identity and observed labels/predictions; feature
    # rows remain out of the ledger. Scores are included only when the fitted
    # estimator exposes predict_proba and the output has the expected shape.
    probability_matrix: np.ndarray | None = None
    if hasattr(estimator, "predict_proba"):
        try:
            candidate_probabilities = np.asarray(
                estimator.predict_proba(X_test), dtype=np.float64
            )
            if (
                candidate_probabilities.shape == (len(y_test), len(classes))
                and np.all(np.isfinite(candidate_probabilities))
                and np.all(candidate_probabilities >= 0)
                and np.all(candidate_probabilities <= 1)
                and np.all(np.abs(candidate_probabilities.sum(axis=1) - 1.0) <= 5e-6)
            ):
                probability_matrix = candidate_probabilities
        except Exception:
            probability_matrix = None

    cases: list[dict[str, Any]] = []
    for position, (expected, predicted) in enumerate(zip(y_test, y_pred)):
        probability_rows = (
            [
                {
                    "class_label": int(classes[index]),
                    "probability": _rounded(probability_matrix[position, index]),
                }
                for index in range(len(classes))
            ]
            if probability_matrix is not None
            else None
        )
        cases.append(
            {
                "sample_id": int(test_indices[position]),
                "expected_class": int(expected),
                "predicted_class": int(predicted),
                "probabilities": probability_rows or None,
            }
        )

    failures: list[dict[str, Any]] = []
    for position in selected_positions:
        position = int(position)
        sample_id = int(test_indices[position])
        point = X_test[position]
        expected_class = int(y_test[position])
        predicted_class = int(y_pred[position])

        probability_rows, predicted_probability = _class_probabilities(
            estimator, point, classes, predicted_class
        )
        true_probability: float | None = None
        if probability_rows:
            for row in probability_rows:
                if row["class_label"] == expected_class:
                    true_probability = row["probability"]
                    break
        margin = (
            _rounded(predicted_probability - true_probability)
            if predicted_probability is not None and true_probability is not None
            else None
        )

        feature_rows = []
        outside_features: list[str] = []
        for feature_index, name in enumerate(feature_names):
            train_min = float(np.min(X_train[:, feature_index]))
            train_max = float(np.max(X_train[:, feature_index]))
            value = float(point[feature_index])
            inside = train_min <= value <= train_max
            if not inside:
                outside_features.append(name)
            feature_rows.append(
                {
                    "name": name,
                    "value": _rounded(value),
                    "train_min": _rounded(train_min),
                    "train_max": _rounded(train_max),
                    "inside_train_range": bool(inside),
                }
            )

        neighbors = _nearest_training_examples(
            X_train,
            y_train,
            train_indices,
            point,
            feature_names,
            neighbor_count,
        )
        decision_path = _decision_path(estimator, point, feature_names)
        contributions = _linear_contributions(
            estimator, point, predicted_class, feature_names
        )
        vote = _neighbor_vote(estimator, point, y_train)

        evidence: list[dict[str, Any]] = []
        if decision_path:
            evidence.append(
                {
                    "kind": "decision_path",
                    "title": "Fitted tree decision path",
                    "items": decision_path,
                    "note": (
                        "The path is measured from the fitted tree. It explains how "
                        "this input reached a leaf, not why the label is correct."
                    ),
                }
            )
        if contributions:
            has_preprocessing = bool(getattr(estimator, "steps", None))
            evidence.append(
                {
                    "kind": "linear_contribution",
                    "title": "Linear score contributions",
                    "items": [
                        f"{row['feature']}: {row['contribution']:+.6f}"
                        for row in contributions
                    ],
                    "note": (
                        "Contribution is coefficient × feature value for the predicted "
                        "class in the fitted model input space. Uploaded local runs use "
                        + ("training-fold standardized features; " if has_preprocessing else "raw feature units; ")
                        + "this is not a causal effect."
                    ),
                }
            )
        if vote:
            evidence.append(
                {
                    "kind": "neighbor_vote",
                    "title": "Model neighbor vote",
                    "items": [
                        f"k={vote['k']}; "
                        + ", ".join(
                            f"class {row['class_label']}: {row['count']}"
                            for row in vote["votes"]
                        ),
                        "Distances: "
                        + ", ".join(f"{value:.4f}" for value in vote["distances"]),
                    ],
                    "note": (
                        "Counts come from the estimator's own kneighbors call in its "
                        "configured distance metric."
                    ),
                }
            )
        if not evidence:
            evidence.append(
                {
                    "kind": "unavailable",
                    "title": "Local attribution unavailable",
                    "items": [],
                    "note": (
                        "This estimator does not expose a supported local attribution "
                        "in the first autopsy slice. No attribution values were invented."
                    ),
                }
            )

        observations = [
            {
                "label": "Held-out failure",
                "detail": (
                    f"Sample #{sample_id} was predicted as class {predicted_class}; "
                    f"the recorded label is class {expected_class}."
                ),
            },
            {
                "label": "Split isolation",
                "detail": (
                    f"The model was fitted on {len(train_indices)} training rows and "
                    f"scored on {len(test_indices)} untouched test rows "
                    f"(test fraction {test_fraction:.2f}, seed {random_state})."
                ),
            },
        ]
        if predicted_probability is not None and true_probability is not None:
            observations.append(
                {
                    "label": "Model score",
                    "detail": (
                        f"Predicted-class score {predicted_probability:.6f}, "
                        f"true-class score {true_probability:.6f}, "
                        f"margin {margin:.6f}. Calibration quality is not evaluated "
                        "by this autopsy."
                    ),
                }
            )
        else:
            observations.append(
                {
                    "label": "Model score",
                    "detail": (
                        "This estimator does not expose predict_proba, so no class "
                        "scores are reported."
                    ),
                }
            )
        if neighbors:
            observations.append(
                {
                    "label": "Local neighborhood",
                    "detail": (
                        f"{neighbor_count} nearest training rows in standardized "
                        "feature space: "
                        + ", ".join(
                            f"#{neighbor['sample_id']} (class {neighbor['label']}, "
                            f"distance {neighbor['distance']:.4f})"
                            for neighbor in neighbors
                        )
                        + "."
                    ),
                }
            )
        if outside_features:
            observations.append(
                {
                    "label": "Extrapolation",
                    "detail": "Outside training range: " + ", ".join(outside_features) + ".",
                }
            )

        proposed_test, unavailable_reason = _proposed_test(
            algorithm,
            effective_hyperparameters,
            extrapolated=bool(outside_features),
            prefer_lower=algorithm == "decision-tree",
        )

        failures.append(
            {
                "sample_id": sample_id,
                "features": feature_rows,
                "expected_class": expected_class,
                "predicted_class": predicted_class,
                "predicted_probability": predicted_probability,
                "true_class_probability": true_probability,
                "margin": margin,
                "probabilities": probability_rows,
                "neighbors": neighbors,
                "neighbor_distance_space": (
                    "Euclidean distance in the train-fit standardized feature space"
                ),
                "evidence": evidence,
                "observations": observations,
                "hypotheses": _hypotheses(
                    sample_id=sample_id,
                    expected_class=expected_class,
                    predicted_class=predicted_class,
                    predicted_probability=predicted_probability,
                    true_class_probability=true_probability,
                    margin=margin,
                    neighbors=neighbors,
                    decision_path=decision_path,
                    outside_features=outside_features,
                ),
                "proposed_test": proposed_test,
                "proposed_test_unavailable_reason": unavailable_reason,
            }
        )

    per_class = [
        {
            "class_label": int(classes[index]),
            "precision": _rounded(precision[index]),
            "recall": _rounded(recall[index]),
            "f1": _rounded(f1[index]),
            "support": int(support[index]),
        }
        for index in range(len(classes))
    ]

    return {
        "schema_version": 1,
        "provenance": {
            "engine": engine,
            "model_class": type(_final_estimator(estimator)).__name__,
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
            "scikit_learn_version": sklearn.__version__,
            "computed_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        },
        "config": {
            "algorithm": algorithm,
            "dataset_name": dataset_name,
            "hyperparameters": dict(hyperparameters),
            "effective_hyperparameters": effective_hyperparameters,
            "noise": float(noise),
            "n_samples": int(len(X)),
            "requested_n_samples": int(
                requested_n_samples if requested_n_samples is not None else n_samples
            ),
            "test_fraction": float(test_fraction),
            "random_state": int(random_state),
        },
        "split": {
            "strategy": "stratified random holdout",
            "train_size": int(len(train_indices)),
            "test_size": int(len(test_indices)),
            "train_sample_ids": [int(index) for index in train_indices],
            "holdout_sample_ids": [int(index) for index in test_indices],
            "test_fraction": float(test_fraction),
            "random_state": int(random_state),
            "note": (
                "The estimator is fitted on training rows only. Every failure case "
                "is drawn from the untouched test rows."
            ),
        },
        "feature_names": list(feature_names),
        "metrics": {
            "accuracy": _rounded(accuracy),
            "balanced_accuracy": _rounded(balanced),
            "errors": failure_count,
            "total": int(len(test_indices)),
            "per_class": per_class,
            "confusion_matrix": [[int(value) for value in row] for row in matrix],
        },
        "cases": cases,
        "failures": failures,
        "failure_count": failure_count,
        "returned_failure_count": len(failures),
        "truncated": failure_count > len(failures),
        "limitations": [
            "Results describe one stratified holdout split and random seed.",
            "Class scores are model outputs, not calibrated probabilities.",
            "Neighbor and attribution evidence describe this fitted model; they do not establish causal reasons.",
            "The first autopsy slice runs through the server API and uses generated or bundled datasets only.",
            "Changing a hyperparameter and rerunning is a new experiment; it does not prove that the parameter caused the original error.",
        ],
    }
