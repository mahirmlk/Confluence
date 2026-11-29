import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from app.algorithms.classification import fit_and_predict_grid
from confluence_ml.algorithms.classification import fit_decision_tree_probability_grid
from confluence_ml.datasets.synthetic import make_blobs_dataset


def test_extracted_decision_tree_grid_matches_existing_estimator():
    X, y = make_blobs_dataset(n_samples=120, noise=0.45, n_classes=2)
    X = StandardScaler().fit_transform(X)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 24), np.linspace(-2, 2, 24))
    params = {"max_depth": 4}

    actual, model = fit_decision_tree_probability_grid(params, X, y, xx, yy)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    expected_model = DecisionTreeClassifier(max_depth=4, random_state=42).fit(X, y)
    expected = expected_model.predict_proba(grid_points)[:, 1].reshape(xx.shape)

    assert actual.shape == xx.shape
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(model.classes_, expected_model.classes_)
    np.testing.assert_array_equal(model.tree_.feature, expected_model.tree_.feature)
    np.testing.assert_array_equal(model.tree_.threshold, expected_model.tree_.threshold)


def test_existing_backend_classification_path_delegates_decision_tree():
    X, y = make_blobs_dataset(n_samples=80, noise=0.5, n_classes=2)
    X = StandardScaler().fit_transform(X)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 18), np.linspace(-2, 2, 18))
    params = {"max_depth": 3}
    expected, _ = fit_decision_tree_probability_grid(params, X, y, xx, yy)
    actual, model = fit_and_predict_grid("decision-tree", params, X, y, xx, yy)

    np.testing.assert_array_equal(actual, expected)
    assert isinstance(model, DecisionTreeClassifier)
    assert model.get_depth() <= 3


def test_decision_tree_hyperparameter_uses_existing_sanitization():
    X, y = make_blobs_dataset(n_samples=30, noise=0.2, n_classes=2)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))

    _, clamped = fit_decision_tree_probability_grid({"max_depth": 80}, X, y, xx, yy)
    _, defaulted = fit_decision_tree_probability_grid({}, X, y, xx, yy)

    assert clamped.max_depth == 50
    assert defaulted.max_depth == 5
