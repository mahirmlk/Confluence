import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier

from app.algorithms.classification import fit_and_predict_grid
from confluence_ml.algorithms.classification import fit_knn_probability_grid
from confluence_ml.datasets.synthetic import make_blobs_dataset


def test_extracted_knn_grid_matches_existing_classifier_defaults_and_neighbors():
    X, y = make_blobs_dataset(n_samples=180, noise=0.45, n_classes=2)
    xx, yy = np.meshgrid(np.linspace(-3, 3, 30), np.linspace(-3, 3, 30))
    params = {"n_neighbors": 7}

    actual, model = fit_knn_probability_grid(params, X, y, xx, yy)
    reference = KNeighborsClassifier(n_neighbors=7).fit(X, y)
    expected = reference.predict_proba(np.column_stack([xx.ravel(), yy.ravel()]))[:, 1].reshape(xx.shape)

    np.testing.assert_array_equal(model.classes_, reference.classes_)
    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=0.0)
    assert np.isfinite(actual).all()
    assert (actual >= 0).all() and (actual <= 1).all()


def test_existing_backend_adapter_delegates_knn_and_keeps_class_column_semantics():
    X, y = make_blobs_dataset(n_samples=120, noise=0.4, n_classes=2)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 19), np.linspace(-2, 2, 19))
    expected, _ = fit_knn_probability_grid({"n_neighbors": 5}, X, y, xx, yy)
    actual, model = fit_and_predict_grid("knn", {"n_neighbors": 5}, X, y, xx, yy)

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(model.classes_, [0, 1])


def test_multiclass_surface_preserves_existing_argmax_encoding():
    X, y = make_blobs_dataset(n_samples=150, noise=0.5, n_classes=3)
    xx, yy = np.meshgrid(np.linspace(-3, 3, 12), np.linspace(-3, 3, 12))
    grid, model = fit_knn_probability_grid({}, X, y, xx, yy)
    expected = model.predict_proba(np.column_stack([xx.ravel(), yy.ravel()])).argmax(axis=1).astype(float).reshape(xx.shape)

    np.testing.assert_array_equal(grid, expected)
    assert set(np.unique(grid)).issubset(set(range(len(model.classes_))))


def test_knn_rejects_malformed_non_finite_grid_inputs():
    X, y = make_blobs_dataset(n_samples=20, noise=0.2, n_classes=2)
    xx, yy = np.meshgrid(np.linspace(-2, 2, 3), np.linspace(-2, 2, 3))
    xx[0, 0] = np.nan
    with pytest.raises(ValueError, match="must be finite"):
        fit_knn_probability_grid({}, X, y, xx, yy)
