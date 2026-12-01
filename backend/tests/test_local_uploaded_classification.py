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


def test_gaussian_nb_uploaded_visualization_rejects_multiclass_target():
    X = np.arange(60, dtype=float).reshape(30, 2)
    y = np.repeat([0, 1, 2], 10)

    with pytest.raises(ValueError, match="binary targets only"):
        run_uploaded_classification_visualization(X, y, "gaussian-nb", {}, resolution=20)


def test_uploaded_visualization_rejects_nonfinite_and_oversized_input():
    X = np.ones((10, 2), dtype=float)
    y = np.asarray([0, 1] * 5)
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        run_uploaded_classification_visualization(X, y, "logistic-regression", {}, resolution=20)
    with pytest.raises(ValueError, match="10 to 1,000 rows"):
        run_uploaded_classification_visualization(np.ones((1_001, 2)), np.asarray([0, 1] * 500 + [0]), "logistic-regression", {}, resolution=20)
