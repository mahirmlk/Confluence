import numpy as np
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

from app.algorithms.classification import fit_and_predict_grid
from confluence_ml.algorithms.classification import fit_random_forest_probability_grid
from confluence_ml.datasets.synthetic import make_blobs_dataset


def test_extracted_random_forest_grid_matches_existing_registry_estimator():
    X, y = make_blobs_dataset(n_samples=120, noise=0.45, n_classes=2)
    X = StandardScaler().fit_transform(X)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 24), np.linspace(-2, 2, 24))

    actual, model = fit_random_forest_probability_grid(
        {"n_estimators": 16}, X, y, xx, yy
    )
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    reference = RandomForestClassifier(n_estimators=16, random_state=42).fit(X, y)
    expected = reference.predict_proba(grid_points)[:, 1].reshape(xx.shape)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(model.classes_, reference.classes_)
    assert model.n_estimators == 16
    assert model.random_state == 42


def test_existing_backend_classification_path_delegates_random_forest():
    X, y = make_blobs_dataset(n_samples=80, noise=0.5, n_classes=2)
    X = StandardScaler().fit_transform(X)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 18), np.linspace(-2, 2, 18))
    params = {"n_estimators": 12}

    expected, _ = fit_random_forest_probability_grid(params, X, y, xx, yy)
    actual, model = fit_and_predict_grid("random-forest", params, X, y, xx, yy)

    np.testing.assert_array_equal(actual, expected)
    assert isinstance(model, RandomForestClassifier)
    assert model.n_estimators == 12


def test_random_forest_core_rejects_tree_counts_above_local_budget():
    X, y = make_blobs_dataset(n_samples=20, noise=0.2, n_classes=2)
    xx, yy = np.meshgrid(np.linspace(-1, 1, 3), np.linspace(-1, 1, 3))

    with pytest.raises(ValueError, match="between 1 and 100"):
        fit_random_forest_probability_grid({"n_estimators": 101}, X, y, xx, yy)
