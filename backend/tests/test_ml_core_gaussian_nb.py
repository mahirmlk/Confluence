import numpy as np
import pytest
from sklearn.naive_bayes import GaussianNB

from app.algorithms.classification import fit_and_predict_grid
from confluence_ml.algorithms.classification import fit_gaussian_nb_probability_grid
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid


def test_extracted_gaussian_nb_grid_matches_existing_estimator():
    X, y = make_blobs_dataset(n_samples=120, noise=0.45, n_classes=2)
    bounds = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 24)
    params = {"var_smoothing": 1e-8}

    actual, model = fit_gaussian_nb_probability_grid(params, X, y, xx, yy)
    expected_model = GaussianNB(var_smoothing=params["var_smoothing"]).fit(X, y)
    expected = expected_model.predict_proba(np.column_stack([xx.ravel(), yy.ravel()]))[:, 1].reshape(xx.shape)

    assert actual.shape == xx.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=1e-14)
    np.testing.assert_array_equal(model.classes_, [0, 1])
    assert np.isfinite(actual).all()
    assert (actual >= 0).all() and (actual <= 1).all()


def test_existing_backend_classification_path_delegates_gaussian_nb():
    X, y = make_blobs_dataset(n_samples=80, noise=0.5, n_classes=2)
    xx, yy = np.meshgrid(np.linspace(-3, 3, 18), np.linspace(-3, 3, 18))
    params = {"var_smoothing": 1e-9}
    expected, _ = fit_gaussian_nb_probability_grid(params, X, y, xx, yy)
    actual, model = fit_and_predict_grid("gaussian-nb", params, X, y, xx, yy)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
    assert isinstance(model, GaussianNB)


@pytest.mark.parametrize(
    ("params", "expected"),
    [({"var_smoothing": -1}, 0.0), ({"var_smoothing": float("nan")}, 1e-9), ({"var_smoothing": 3}, 1.0)],
)
def test_gaussian_nb_uses_existing_hyperparameter_sanitization(params, expected):
    X, y = make_blobs_dataset(n_samples=20, noise=0.2, n_classes=2)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    _, model = fit_gaussian_nb_probability_grid(params, X, y, xx, yy)
    assert model.var_smoothing == expected


def test_gaussian_nb_uses_the_same_second_probability_column_as_legacy_path():
    X, y = make_blobs_dataset(n_samples=30, noise=0.2, n_classes=2)
    y = y + 1
    xx, yy = np.meshgrid(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    actual, model = fit_gaussian_nb_probability_grid({}, X, y, xx, yy)
    expected = model.predict_proba(np.column_stack([xx.ravel(), yy.ravel()]))[:, 1].reshape(xx.shape)
    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(model.classes_, [1, 2])
