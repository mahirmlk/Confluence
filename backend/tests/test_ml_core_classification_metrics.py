import numpy as np
import pytest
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
from sklearn.preprocessing import label_binarize as sklearn_label_binarize

from app.algorithms.classification import CLASSIFICATION_ALGORITHMS
from confluence_ml.algorithms.metrics import compute_classification_coefficients_from_data, compute_classification_cross_validation_from_data, compute_classification_learning_curve_from_data, compute_classification_metrics
from confluence_ml.datasets.visualization import generate_builtin_dataset
from app.grid import extract_contours
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid


@pytest.mark.parametrize(
    ("dataset_name", "algorithm", "expected_type"),
    [("blobs", "logistic-regression", "linear"), ("blobs", "random-forest", "tree"), ("blobs-3class", "gaussian-nb", "other")],
)
def test_shared_classifier_coefficients_preserve_legacy_model_summary(dataset_name, algorithm, expected_type):
    X, y = generate_builtin_dataset(dataset_name, n_samples=90, noise=0.4)
    estimator = CLASSIFICATION_ALGORITHMS[algorithm]({})
    estimator.fit(X, y)
    if expected_type == "linear":
        coefficients = estimator.coef_[0] if estimator.coef_.ndim > 1 else estimator.coef_
        raw_intercept = getattr(estimator, "intercept_", 0)
        intercept = float(raw_intercept[0]) if hasattr(raw_intercept, "__len__") else float(raw_intercept)
        names = [f"Feature {index + 1}" for index in range(X.shape[1])]
    elif expected_type == "tree":
        coefficients = estimator.feature_importances_
        intercept = 0.0
        names = [f"Feature {index + 1}" for index in range(X.shape[1])]
    else:
        coefficients = []
        intercept = 0.0
        names = []

    actual = compute_classification_coefficients_from_data(
        algorithm, {}, X, y, estimator_factory=lambda values: CLASSIFICATION_ALGORITHMS[algorithm](values)
    )

    assert actual["model_type"] == expected_type
    np.testing.assert_allclose(actual["coefficients"], coefficients, rtol=0, atol=0)
    assert actual["intercept"] == pytest.approx(intercept)
    assert actual["feature_names"] == names


@pytest.mark.parametrize(
    ("dataset_name", "algorithm"),
    [("blobs", "logistic-regression"), ("blobs-3class", "gaussian-nb")],
)
def test_shared_classification_cross_validation_preserves_fold_accuracy_and_surfaces(dataset_name, algorithm):
    X, y = generate_builtin_dataset(dataset_name, n_samples=90, noise=0.4)
    bounds = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 50)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    expected_folds = []
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold_index, (train_index, test_index) in enumerate(splitter.split(X, y)):
        estimator = CLASSIFICATION_ALGORITHMS[algorithm]({})
        estimator.fit(X[train_index], y[train_index])
        accuracy = accuracy_score(y[test_index], estimator.predict(X[test_index]))
        probabilities = estimator.predict_proba(grid_points)
        surface = probabilities[:, 1] if probabilities.shape[1] == 2 else probabilities.max(axis=1)
        grid = surface.reshape(xx.shape)
        expected_folds.append({
            "fold": fold_index + 1,
            "accuracy": accuracy,
            "grid": grid,
            "contour_lines": extract_contours(grid, threshold=0.5),
        })

    actual = compute_classification_cross_validation_from_data(
        algorithm, {}, X, y, n_folds=5,
        estimator_factory=lambda values: CLASSIFICATION_ALGORITHMS[algorithm](values),
        contour_extractor=lambda grid: extract_contours(grid, threshold=0.5),
    )

    assert actual["mean_accuracy"] == pytest.approx(np.mean([fold["accuracy"] for fold in expected_folds]))
    assert actual["std_accuracy"] == pytest.approx(np.std([fold["accuracy"] for fold in expected_folds]))
    for actual_fold, expected_fold in zip(actual["folds"], expected_folds):
        assert actual_fold["fold"] == expected_fold["fold"]
        assert actual_fold["accuracy"] == pytest.approx(expected_fold["accuracy"])
        np.testing.assert_allclose(actual_fold["grid"], expected_fold["grid"], rtol=0, atol=0)
        assert actual_fold["contour_lines"] == expected_fold["contour_lines"]


@pytest.mark.parametrize(
    ("dataset_name", "algorithm"),
    [("blobs", "logistic-regression"), ("blobs-3class", "gaussian-nb")],
)
def test_shared_classification_learning_curve_matches_legacy_stratified_fit_loop(dataset_name, algorithm):
    X, y = generate_builtin_dataset(dataset_name, n_samples=90, noise=0.4)
    classes, counts = np.unique(y, return_counts=True)
    folds = min(5, int(counts.min()))
    rng = np.random.RandomState(42)
    per_class_rows = [rng.permutation(np.flatnonzero(y == label)).tolist() for label in classes]
    row_order = [per_class_rows[class_index][row]
                 for row in range(max(counts)) for class_index in range(len(classes))
                 if row < len(per_class_rows[class_index])]
    expected_sizes, expected_train, expected_validation = [], [], []
    for fraction in np.linspace(0.1, 1.0, 10):
        size = min(len(X), max(10, int(len(X) * fraction), len(classes) * folds))
        expected_sizes.append(size)
        selected = np.asarray(row_order[:size], dtype=int)
        X_subset, y_subset = X[selected], y[selected]
        split_count = min(folds, int(np.unique(y_subset, return_counts=True)[1].min()))
        splitter = StratifiedKFold(n_splits=split_count, shuffle=True, random_state=42)
        train_scores, validation_scores = [], []
        for train_index, validation_index in splitter.split(X_subset, y_subset):
            estimator = CLASSIFICATION_ALGORITHMS[algorithm]({})
            estimator.fit(X_subset[train_index], y_subset[train_index])
            train_scores.append(accuracy_score(y_subset[train_index], estimator.predict(X_subset[train_index])))
            validation_scores.append(accuracy_score(y_subset[validation_index], estimator.predict(X_subset[validation_index])))
        expected_train.append(float(np.mean(train_scores)))
        expected_validation.append(float(np.mean(validation_scores)))

    actual = compute_classification_learning_curve_from_data(algorithm, {}, X, y)

    assert actual["train_sizes"] == expected_sizes
    np.testing.assert_allclose(actual["train_scores"], expected_train, rtol=0, atol=0)
    np.testing.assert_allclose(actual["validation_scores"], expected_validation, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("dataset_name", "algorithm"),
    [("blobs", "logistic-regression"), ("blobs-3class", "gaussian-nb")],
)
def test_shared_classification_metrics_match_legacy_stratified_oof_contract(dataset_name, algorithm):
    X, y = generate_builtin_dataset(dataset_name, n_samples=90, noise=0.4)
    classes, counts = np.unique(y, return_counts=True)
    cv = StratifiedKFold(n_splits=min(5, int(counts.min())), shuffle=True, random_state=42)
    probabilities = cross_val_predict(
        CLASSIFICATION_ALGORITHMS[algorithm]({}), X, y, cv=cv, method="predict_proba"
    )
    predictions = classes[probabilities.argmax(axis=1)]
    if len(classes) == 2:
        fpr, tpr, _ = roc_curve(y, probabilities[:, 1], pos_label=classes[1])
        average = "binary"
    else:
        binary_y = sklearn_label_binarize(y, classes=classes)
        fpr, tpr, _ = roc_curve(binary_y.ravel(), probabilities.ravel())
        average = "micro"

    expected = compute_classification_metrics(algorithm, {}, X, y)

    assert expected["accuracy"] == pytest.approx(accuracy_score(y, predictions))
    assert expected["precision"] == pytest.approx(precision_score(y, predictions, average="weighted", zero_division=0))
    assert expected["recall"] == pytest.approx(recall_score(y, predictions, average="weighted", zero_division=0))
    assert expected["f1"] == pytest.approx(f1_score(y, predictions, average="weighted", zero_division=0))
    assert expected["confusion_matrix"] == confusion_matrix(y, predictions, labels=classes).tolist()
    assert expected["roc_curve"]["average"] == average
    np.testing.assert_allclose(expected["roc_curve"]["fpr"], fpr, rtol=0, atol=0)
    np.testing.assert_allclose(expected["roc_curve"]["tpr"], tpr, rtol=0, atol=0)
    assert expected["log_loss"] == pytest.approx(log_loss(y, probabilities, labels=classes))


def test_shared_classification_metrics_reject_classes_without_two_fold_support():
    X = np.arange(10, dtype=float).reshape(5, 2)
    y = np.array([0, 0, 0, 0, 1])

    with pytest.raises(ValueError, match="at least two samples per class"):
        compute_classification_metrics("logistic-regression", {}, X, y)


def test_shared_classification_metrics_bound_knn_to_the_smallest_actual_training_fold():
    X = np.arange(80, dtype=float).reshape(40, 2)
    y = np.array([0, 1] * 20)

    with pytest.raises(ValueError, match="smallest stratified training fold"):
        compute_classification_metrics("knn", {"n_neighbors": 33}, X, y)


def test_shared_classification_metrics_reject_non_finite_feature_values():
    X = np.array([[0.0], [1.0], [np.nan], [3.0]])
    y = np.array([0, 0, 1, 1])

    with pytest.raises(ValueError, match="features must be finite"):
        compute_classification_metrics("logistic-regression", {}, X, y)
