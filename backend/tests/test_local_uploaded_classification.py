import numpy as np
import pytest

from confluence_ml.algorithms.classification import run_uploaded_classification_visualization


@pytest.mark.parametrize(
    "algorithm,params",
    [
        ("logistic-regression", {"C": 1.0}),
        ("gaussian-nb", {"var_smoothing": 1e-9}),
        ("decision-tree", {"max_depth": 4}),
        ("knn", {"n_neighbors": 3}),
        ("random-forest", {"n_estimators": 12}),
    ],
)
def test_uploaded_two_feature_binary_classification_is_finite(algorithm, params):
    rng = np.random.default_rng(42)
    X = np.concatenate([rng.normal(-1.0, 0.3, (20, 2)), rng.normal(1.0, 0.3, (20, 2))])
    y = np.asarray([0] * 20 + [1] * 20)

    result = run_uploaded_classification_visualization(X, y, algorithm, params, resolution=24)

    grid = np.asarray(result["grid"])
    assert grid.shape == (24, 24)
    assert np.isfinite(grid).all()
    assert len(result["points_x"]) == len(y)
    assert result["viz_metadata"]["original_features"] == 2
    assert result["grid_bounds"]["x_min"] < result["grid_bounds"]["x_max"]


def test_uploaded_multiclass_surface_uses_encoded_class_indices():
    rng = np.random.default_rng(42)
    X = np.concatenate([rng.normal((-2, 0), 0.2, (12, 2)), rng.normal((2, 0), 0.2, (12, 2)), rng.normal((0, 2), 0.2, (12, 2))])
    y = np.repeat([0, 1, 2], 12)

    result = run_uploaded_classification_visualization(X, y, "decision-tree", {"max_depth": 4}, resolution=20)

    grid = np.asarray(result["grid"])
    assert np.isfinite(grid).all()
    assert set(np.unique(grid)).issubset({0.0, 1.0, 2.0})


def test_uploaded_multiclass_gaussian_nb_surface_uses_encoded_class_indices():
    rng = np.random.default_rng(42)
    X = np.concatenate([rng.normal((-2, 0), 0.2, (18, 2)), rng.normal((2, 0), 0.2, (18, 2)), rng.normal((0, 2), 0.2, (18, 2))])
    y = np.repeat([0, 1, 2], 18)

    result = run_uploaded_classification_visualization(X, y, "gaussian-nb", {"var_smoothing": 1e-9}, resolution=20)

    grid = np.asarray(result["grid"])
    assert np.isfinite(grid).all()
    assert np.equal(grid, np.floor(grid)).all()
    assert set(np.unique(grid)).issubset({0.0, 1.0, 2.0})


def test_uploaded_classification_rejects_noncontiguous_encoded_labels():
    X = np.arange(60, dtype=float).reshape(30, 2)
    y = np.repeat([0, 2], 15)

    with pytest.raises(ValueError, match="2 to 10 classes"):
        run_uploaded_classification_visualization(X, y, "gaussian-nb", {}, resolution=20)


def test_uploaded_four_feature_classification_uses_measured_two_component_pca():
    rng = np.random.default_rng(42)
    X = rng.normal(size=(60, 4))
    X[:30, 0] -= 1.5
    X[30:, 0] += 1.5
    y = np.asarray([0] * 30 + [1] * 30)

    result = run_uploaded_classification_visualization(X, y, "decision-tree", {"max_depth": 4}, resolution=20)

    metadata = result["viz_metadata"]
    assert np.asarray(result["points_x"]).shape == (60, 2)
    assert np.asarray(result["grid"]).shape == (20, 20)
    assert np.isfinite(result["grid"]).all()
    assert metadata["original_features"] == 4
    assert metadata["displayed_dimensions"] == 2
    assert metadata["pca_applied"] is True
    assert len(metadata["explained_variance_ratio"]) == 2
    assert metadata["total_variance_explained"] == pytest.approx(sum(metadata["explained_variance_ratio"]))


def test_uploaded_visualization_rejects_nonfinite_and_oversized_input():
    X = np.ones((10, 2), dtype=float)
    y = np.asarray([0, 1] * 5)
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        run_uploaded_classification_visualization(X, y, "logistic-regression", {}, resolution=20)
    with pytest.raises(ValueError, match="10 to 1,000 rows"):
        run_uploaded_classification_visualization(np.ones((1_001, 2)), np.asarray([0, 1] * 500 + [0]), "logistic-regression", {}, resolution=20)
