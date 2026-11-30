import numpy as np
import pytest

from confluence_ml.algorithms.regression import (
    fit_linear_regression_grid,
    fit_regression_grid,
    prepare_regression_visualization_features,
)
from confluence_ml.datasets.regression import make_sine_regression_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid
from app.algorithms.regression import fit_and_predict_grid_regression
from app.pipeline import VisualizationPipeline
from app.routers.regression import make_sine_dataset


def test_extracted_sine_generator_matches_existing_backend_exactly():
    for n_samples, noise in ((40, 0.0), (120, 0.8)):
        core_X, core_y = make_sine_regression_dataset(n_samples, noise)
        backend_X, backend_y = make_sine_dataset(n_samples, noise)
        np.testing.assert_array_equal(core_X, backend_X)
        np.testing.assert_array_equal(core_y, backend_y)


def test_linear_regression_core_matches_existing_pipeline_and_estimator():
    X, y = make_sine_dataset(n_samples=150, noise=0.35)
    legacy_X, legacy_metadata = VisualizationPipeline().process(X, "linear-regression")
    core_X, core_metadata = prepare_regression_visualization_features(X)
    np.testing.assert_allclose(core_X, legacy_X, rtol=0, atol=0)
    assert core_metadata == {key: legacy_metadata[key] for key in core_metadata}

    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 24)
    legacy_grid, _ = fit_and_predict_grid_regression(
        "linear-regression", {}, legacy_X, y, xx, yy
    )
    core_grid = fit_linear_regression_grid(core_X, y, xx, yy)
    np.testing.assert_allclose(core_grid, legacy_grid, rtol=0, atol=1e-12)
    assert np.isfinite(core_grid).all()
    assert core_grid.shape == (24, 24)


@pytest.mark.parametrize("alpha", [0.01, 0.75, 100.0])
def test_ridge_core_matches_existing_backend_estimator(alpha):
    X, y = make_sine_dataset(n_samples=150, noise=0.35)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 24)
    backend_grid, _ = fit_and_predict_grid_regression("ridge", {"alpha": alpha}, core_X, y, xx, yy)
    core_grid = fit_regression_grid("ridge", {"alpha": alpha}, core_X, y, xx, yy)
    np.testing.assert_allclose(core_grid, backend_grid, rtol=0, atol=1e-12)
    assert np.isfinite(core_grid).all()


def test_ridge_core_rejects_invalid_alpha_and_unknown_algorithm():
    X, y = make_sine_dataset(n_samples=40, noise=0.3)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 10)
    with pytest.raises(ValueError, match="Ridge alpha"):
        fit_regression_grid("ridge", {"alpha": 0}, core_X, y, xx, yy)
    with pytest.raises(ValueError, match="Unsupported local regression algorithm"):
        fit_regression_grid("unknown", {}, core_X, y, xx, yy)


@pytest.mark.parametrize("algorithm,params", [
    ("lasso", {"alpha": 0.01}),
    ("lasso", {"alpha": 0.75}),
    ("lasso", {"alpha": 100.0}),
    ("elastic-net", {"alpha": 0.01, "l1_ratio": 0.0}),
    ("elastic-net", {"alpha": 0.75, "l1_ratio": 0.5}),
    ("elastic-net", {"alpha": 100.0, "l1_ratio": 1.0}),
])
def test_regularized_regression_core_matches_existing_backend_estimator(algorithm, params):
    X, y = make_sine_dataset(n_samples=150, noise=0.35)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 24)
    backend_grid, _ = fit_and_predict_grid_regression(algorithm, params, core_X, y, xx, yy)
    core_grid = fit_regression_grid(algorithm, params, core_X, y, xx, yy)
    np.testing.assert_allclose(core_grid, backend_grid, rtol=0, atol=1e-12)
    assert np.isfinite(core_grid).all()


@pytest.mark.parametrize("algorithm,params", [
    ("lasso", {"alpha": 0}),
    ("lasso", {"alpha": 101}),
    ("elastic-net", {"alpha": 1, "l1_ratio": -0.1}),
    ("elastic-net", {"alpha": 1, "l1_ratio": 1.1}),
    ("elastic-net", {"alpha": 1, "l1_ratio": True}),
])
def test_regularized_regression_core_rejects_invalid_parameters(algorithm, params):
    X, y = make_sine_dataset(n_samples=40, noise=0.3)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 10)
    with pytest.raises(ValueError):
        fit_regression_grid(algorithm, params, core_X, y, xx, yy)


@pytest.mark.parametrize("algorithm,params", [
    ("svr-linear", {"C": 0.01}),
    ("svr-rbf", {"C": 2.5}),
    ("svr-poly", {"C": 100.0, "degree": 5}),
])
def test_svr_core_matches_existing_backend_estimator(algorithm, params):
    X, y = make_sine_dataset(n_samples=120, noise=0.35)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 20)
    backend_grid, _ = fit_and_predict_grid_regression(algorithm, params, core_X, y, xx, yy)
    core_grid = fit_regression_grid(algorithm, params, core_X, y, xx, yy)
    np.testing.assert_allclose(core_grid, backend_grid, rtol=0, atol=1e-12)
    assert np.isfinite(core_grid).all()


@pytest.mark.parametrize("algorithm,params", [
    ("svr-linear", {"C": 0}),
    ("svr-rbf", {"C": 101}),
    ("svr-poly", {"C": 1, "degree": 1}),
    ("svr-poly", {"C": 1, "degree": 6}),
    ("svr-rbf", {"C": True}),
])
def test_svr_core_rejects_invalid_parameters(algorithm, params):
    X, y = make_sine_dataset(n_samples=40, noise=0.3)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 10)
    with pytest.raises(ValueError):
        fit_regression_grid(algorithm, params, core_X, y, xx, yy)


@pytest.mark.parametrize("max_depth", [1, 5, 20])
def test_decision_tree_regressor_core_matches_existing_backend_estimator(max_depth):
    X, y = make_sine_dataset(n_samples=150, noise=0.35)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 24)
    params = {"max_depth": max_depth}
    backend_grid, _ = fit_and_predict_grid_regression("decision-tree-regressor", params, core_X, y, xx, yy)
    core_grid = fit_regression_grid("decision-tree-regressor", params, core_X, y, xx, yy)
    np.testing.assert_array_equal(core_grid, backend_grid)
    assert np.isfinite(core_grid).all()


def test_decision_tree_regressor_rejects_invalid_depth():
    X, y = make_sine_dataset(n_samples=40, noise=0.3)
    core_X, _ = prepare_regression_visualization_features(X)
    bounds = compute_grid_bounds(core_X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 10)
    with pytest.raises(ValueError, match="max_depth"):
        fit_regression_grid("decision-tree-regressor", {"max_depth": 21}, core_X, y, xx, yy)


@pytest.mark.parametrize("X,y,xx,yy", [
    (np.zeros((1, 2)), np.zeros(1), np.zeros((2, 2)), np.zeros((2, 2))),
    (np.array([[0.0, np.nan], [1.0, 2.0]]), np.zeros(2), np.zeros((2, 2)), np.zeros((2, 2))),
])
def test_regression_core_rejects_invalid_features(X, y, xx, yy):
    with pytest.raises(ValueError):
        prepare_regression_visualization_features(X)


def test_regression_core_rejects_nonfinite_target():
    with pytest.raises(ValueError, match="finite"):
        fit_linear_regression_grid(
            np.array([[0.0, 0.0], [1.0, 1.0]]),
            np.array([0.0, np.inf]),
            np.zeros((2, 2)),
            np.zeros((2, 2)),
        )


def test_sine_generator_rejects_unbounded_inputs():
    with pytest.raises(ValueError):
        make_sine_regression_dataset(1, 0.3)
    with pytest.raises(ValueError):
        make_sine_regression_dataset(30, float("nan"))
