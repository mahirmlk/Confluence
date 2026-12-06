"""Shared held-out metric calculations for the existing classification API."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.preprocessing import label_binarize

from confluence_ml.algorithms.classification import build_classification_estimator
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid


def compute_decision_path_from_data(
    algorithm_name: str,
    hyperparameters: dict,
    X: np.ndarray,
    y: np.ndarray,
    point: list[float],
    *,
    estimator_factory: Callable[[dict], object] | None = None,
) -> dict:
    """Fit the existing classifier and describe its measured decision evidence."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or y.shape != (X.shape[0],):
        raise ValueError("Decision path requires aligned feature rows and labels.")
    if not np.isfinite(X).all() or not np.isfinite(np.asarray(point, dtype=float)).all():
        raise ValueError("Decision path features and query point must be finite.")
    model = estimator_factory(hyperparameters) if estimator_factory else build_classification_estimator(
        algorithm_name, hyperparameters
    )
    model.fit(X, y)
    prediction = int(model.predict(np.asarray(point, dtype=float).reshape(1, -1))[0])

    path: list[str] = []
    if hasattr(model, "tree_"):
        tree = model.tree_
        node = 0
        while tree.children_left[node] != tree.children_right[node]:
            feature = tree.feature[node]
            threshold = tree.threshold[node]
            if point[feature] <= threshold:
                path.append(f"Feature {feature+1} <= {threshold:.3f} → left")
                node = tree.children_left[node]
            else:
                path.append(f"Feature {feature+1} > {threshold:.3f} → right")
                node = tree.children_right[node]
        path.append(f"Leaf: class {prediction}")
        model_type = "tree"
    elif hasattr(model, "estimators_"):
        if hasattr(model, "feature_importances_"):
            importances = model.feature_importances_
            for feature in np.argsort(importances)[::-1][:3]:
                path.append(f"Feature {feature+1}: importance {importances[feature]:.3f}")
            path.append(f"Ensemble prediction: class {prediction}")
        else:
            path.append(f"Model prediction: class {prediction}")
        model_type = "ensemble"
    elif hasattr(model, "coef_"):
        coefficients = model.coef_[0] if model.coef_.ndim > 1 else model.coef_
        for index, coefficient in enumerate(coefficients):
            path.append(f"Feature {index+1}: weight {coefficient:.3f}")
        path.append(f"Prediction: class {prediction}")
        model_type = "linear"
    else:
        path.append(f"Model prediction: class {prediction}")
        model_type = "other"

    return {"path": path, "prediction": prediction, "model_type": model_type}


def compute_classification_coefficients_from_data(
    algorithm_name: str,
    hyperparameters: dict,
    X: np.ndarray,
    y: np.ndarray,
    *,
    estimator_factory: Callable[[dict], object] | None = None,
) -> dict:
    """Return the legacy linear coefficient or tree-importance view for real fitted data."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or y.shape != (X.shape[0],):
        raise ValueError("Classifier coefficients require aligned feature rows and labels.")
    if not np.isfinite(X).all():
        raise ValueError("Classifier coefficient features must be finite.")
    estimator = estimator_factory(hyperparameters) if estimator_factory else build_classification_estimator(
        algorithm_name, hyperparameters
    )
    estimator.fit(X, y)
    if hasattr(estimator, "coef_"):
        coefficients = np.asarray(estimator.coef_, dtype=float)
        if coefficients.ndim > 1:
            coefficients = coefficients[0]
        raw_intercept = getattr(estimator, "intercept_", 0)
        intercept_values = np.asarray(raw_intercept, dtype=float)
        intercept = float(intercept_values.flat[0]) if intercept_values.size else 0.0
        model_type = "linear"
    elif hasattr(estimator, "feature_importances_"):
        coefficients = np.asarray(estimator.feature_importances_, dtype=float)
        intercept = 0.0
        model_type = "tree"
    else:
        coefficients = np.asarray([], dtype=float)
        intercept = 0.0
        model_type = "other"
    if coefficients.ndim != 1 or not np.isfinite(coefficients).all() or not np.isfinite(intercept):
        raise ValueError("Classifier coefficient outputs must be finite one-dimensional values.")
    if model_type != "other" and len(coefficients) != X.shape[1]:
        raise ValueError("Classifier coefficient count must match the fitted feature count.")
    return {
        "coefficients": coefficients.tolist(),
        "intercept": intercept,
        "feature_names": [f"Feature {index + 1}" for index in range(X.shape[1])] if model_type != "other" else [],
        "model_type": model_type,
    }


def compute_classification_cross_validation_from_data(
    algorithm_name: str,
    hyperparameters: dict,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    estimator_factory: Callable[[dict], object] | None = None,
    contour_extractor: Callable[[np.ndarray], list[list[list[float]]]] | None = None,
) -> dict:
    """Preserve the legacy fold accuracy and per-fold 50x50 decision surfaces."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] != 2 or y.shape != (X.shape[0],):
        raise ValueError("Classification cross-validation requires aligned two-feature rows and labels.")
    if not np.isfinite(X).all():
        raise ValueError("Classification cross-validation features must be finite.")
    if isinstance(n_folds, (bool, np.bool_)) or not isinstance(n_folds, (int, np.integer)) or not 2 <= n_folds <= 10:
        raise ValueError("Classification cross-validation supports 2 to 10 folds.")
    classes, class_counts = np.unique(y, return_counts=True)
    if int(class_counts.min()) < n_folds:
        raise ValueError("Each class must have at least n_folds samples for stratified cross-validation.")
    if contour_extractor is None:
        from skimage.measure import find_contours

        contour_extractor = lambda grid: [contour.tolist() for contour in find_contours(grid, level=0.5)]

    cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=42)
    bounds = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 50)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    folds: list[dict] = []
    for fold_index, (train_index, test_index) in enumerate(cv.split(X, y)):
        estimator = estimator_factory(hyperparameters) if estimator_factory else build_classification_estimator(
            algorithm_name, hyperparameters
        )
        if algorithm_name == "knn":
            neighbors = hyperparameters.get("n_neighbors", 5)
            if isinstance(neighbors, (bool, np.bool_)) or not isinstance(neighbors, (int, np.integer)) or not 1 <= neighbors <= len(train_index):
                raise ValueError("KNN neighbors must not exceed the smallest cross-validation training fold.")
        estimator.fit(X[train_index], y[train_index])
        accuracy = float(accuracy_score(y[test_index], estimator.predict(X[test_index])))
        probabilities = np.asarray(estimator.predict_proba(grid_points), dtype=float)
        if probabilities.ndim != 2 or probabilities.shape[0] != len(grid_points) or not np.isfinite(probabilities).all():
            raise ValueError("Cross-validation probability grids must be finite and match the prediction grid.")
        if probabilities.shape[1] != len(classes):
            raise ValueError("Cross-validation probability columns must match the observed class count.")
        if (probabilities < -1e-8).any() or not np.allclose(probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-6):
            raise ValueError("Cross-validation probability rows must be normalized and non-negative.")
        surface = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities.max(axis=1)
        grid = surface.reshape(xx.shape)
        folds.append({
            "fold": fold_index + 1,
            "accuracy": accuracy,
            "grid": grid.tolist(),
            "contour_lines": contour_extractor(grid),
            "grid_bounds": {"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
        })

    accuracies = [fold["accuracy"] for fold in folds]
    return {"folds": folds, "mean_accuracy": float(np.mean(accuracies)), "std_accuracy": float(np.std(accuracies))}


def compute_classification_learning_curve_from_data(
    algorithm_name: str,
    hyperparameters: dict,
    X: np.ndarray,
    y: np.ndarray,
    *,
    estimator_factory: Callable[[dict], object] | None = None,
) -> dict:
    """Match the legacy deterministic, approximately stratified learning curve."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or y.shape != (X.shape[0],):
        raise ValueError("Classification learning curves require aligned feature rows and labels.")
    if not np.isfinite(X).all():
        raise ValueError("Classification learning-curve features must be finite.")
    classes, class_counts = np.unique(y, return_counts=True)
    folds = min(5, int(class_counts.min()))
    if folds < 2:
        raise ValueError("Learning curves require at least two samples per class.")

    rng = np.random.RandomState(42)
    class_indices = [rng.permutation(np.flatnonzero(y == label)).tolist() for label in classes]
    stratified_order = []
    for offset in range(max(class_counts)):
        for indices in class_indices:
            if offset < len(indices):
                stratified_order.append(indices[offset])
    stratified_order = np.asarray(stratified_order, dtype=int)

    train_sizes: list[int] = []
    train_scores: list[float] = []
    validation_scores: list[float] = []
    for fraction in np.linspace(0.1, 1.0, 10):
        size = min(len(X), max(10, int(len(X) * fraction), len(classes) * folds))
        train_sizes.append(size)
        selected = stratified_order[:size]
        X_subset, y_subset = X[selected], y[selected]
        subset_counts = np.unique(y_subset, return_counts=True)[1]
        split_count = min(folds, int(subset_counts.min()))
        splitter = StratifiedKFold(n_splits=split_count, shuffle=True, random_state=42)
        fold_train_scores: list[float] = []
        fold_validation_scores: list[float] = []
        for train_index, validation_index in splitter.split(X_subset, y_subset):
            X_train, X_validation = X_subset[train_index], X_subset[validation_index]
            y_train, y_validation = y_subset[train_index], y_subset[validation_index]
            estimator = estimator_factory(hyperparameters) if estimator_factory else build_classification_estimator(
                algorithm_name, hyperparameters
            )
            if algorithm_name == "knn":
                neighbors = hyperparameters.get("n_neighbors", 5)
                if isinstance(neighbors, (bool, np.bool_)) or not isinstance(neighbors, (int, np.integer)) or not 1 <= neighbors <= len(train_index):
                    raise ValueError("KNN neighbors must not exceed the smallest learning-curve training fold.")
            estimator.fit(X_train, y_train)
            fold_train_scores.append(float(accuracy_score(y_train, estimator.predict(X_train))))
            fold_validation_scores.append(float(accuracy_score(y_validation, estimator.predict(X_validation))))
        train_scores.append(float(np.mean(fold_train_scores)))
        validation_scores.append(float(np.mean(fold_validation_scores)))
    if not np.isfinite(train_scores).all() or not np.isfinite(validation_scores).all():
        raise ValueError("Classification learning-curve scores must be finite.")
    return {"train_sizes": train_sizes, "train_scores": train_scores, "validation_scores": validation_scores}


def compute_classification_metrics(
    algorithm_name: str,
    hyperparameters: dict,
    X: np.ndarray,
    y: np.ndarray,
) -> dict:
    """Match the legacy API's stratified out-of-fold classification metrics."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[0] < 2 or X.shape[1] < 1 or y.shape != (X.shape[0],):
        raise ValueError("Classification metrics require aligned feature rows and labels.")
    if not np.isfinite(X).all():
        raise ValueError("Classification metric features must be finite.")
    classes, class_counts = np.unique(y, return_counts=True)
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("Classification metrics require at least two samples per class for held-out cross-validation")

    model = build_classification_estimator(algorithm_name, hyperparameters)
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    folds = list(cv.split(X, y))
    if algorithm_name == "knn":
        neighbors = hyperparameters.get("n_neighbors", 5) if isinstance(hyperparameters, dict) else 5
        smallest_training_fold = min(len(train_indices) for train_indices, _ in folds)
        if isinstance(neighbors, (bool, np.bool_)) or not isinstance(neighbors, (int, np.integer)) or not 1 <= neighbors <= smallest_training_fold:
            raise ValueError("KNN neighbors must not exceed the smallest stratified training fold.")
    y_probas = np.asarray(cross_val_predict(model, X, y, cv=folds, method="predict_proba"), dtype=float)
    if y_probas.shape != (len(y), len(classes)) or not np.isfinite(y_probas).all():
        raise ValueError("Classification metric probabilities must be finite and match the observed classes.")
    if (y_probas < -1e-8).any() or not np.allclose(y_probas.sum(axis=1), 1.0, rtol=0, atol=1e-6):
        raise ValueError("Classification metric probability rows must be normalized and non-negative.")
    y_pred = classes[y_probas.argmax(axis=1)]

    roc: dict[str, object]
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y, y_probas[:, 1], pos_label=classes[1])
        roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "average": "binary"}
    else:
        y_binary = label_binarize(y, classes=classes)
        fpr, tpr, _ = roc_curve(y_binary.ravel(), y_probas.ravel())
        roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "average": "micro"}

    try:
        loss = float(log_loss(y, y_probas, labels=classes))
    except ValueError:
        loss = None

    return {
        "accuracy": float(accuracy_score(y, y_pred)),
        "precision": float(precision_score(y, y_pred, average="weighted", zero_division=0)),
        "recall": float(recall_score(y, y_pred, average="weighted", zero_division=0)),
        "f1": float(f1_score(y, y_pred, average="weighted", zero_division=0)),
        "confusion_matrix": confusion_matrix(y, y_pred, labels=classes).tolist(),
        "roc_curve": roc,
        "log_loss": loss,
    }
