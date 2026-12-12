import numpy as np
import pytest

from confluence_ml.algorithms.regression import compute_regression_cross_validation_from_data, compute_regression_learning_curve_from_data, compute_regression_metrics, fit_regression_grid, prepare_regression_visualization_features
from confluence_ml.datasets.regression import make_regression_dataset
from sklearn.datasets import load_diabetes
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict
from app.algorithms.regression import REGRESSION_ALGORITHMS
from app.pipeline import VisualizationPipeline
from app.algorithms.metrics import compute_regression_cross_validation, compute_regression_learning_curve


def test_knn_regression_uses_bounded_neighbors_for_finite_grid_predictions():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    y = np.array([0.0, 10.0, 20.0, 30.0])
    xx = np.array([[0.1, 2.9]])
    yy = np.zeros_like(xx)

    predictions = fit_regression_grid(
        "knn-regressor", {"n_neighbors": 2}, X, y, xx, yy
    )

    np.testing.assert_allclose(predictions, [[5.0, 25.0]])
    assert np.isfinite(predictions).all()


@pytest.mark.parametrize(
    "params",
    [
        {"n_neighbors": 0},
        {"n_neighbors": 5},
        {"n_neighbors": True},
        {"n_neighbors": 2, "weights": "distance"},
    ],
)
def test_knn_regression_rejects_invalid_neighbor_parameters(params):
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])
    y = np.array([0.0, 10.0, 20.0, 30.0])
    grid = np.array([[0.5]])

    with pytest.raises(ValueError, match="KNN Regressor"):
        fit_regression_grid("knn-regressor", params, X, y, grid, grid)


@pytest.mark.parametrize("algorithm", ["random-forest-regressor", "gradient-boosting-regressor"])
def test_tree_ensemble_regressors_are_seeded_and_return_finite_prediction_grids(algorithm):
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 1.0], [3.0, 1.0], [4.0, 0.0], [5.0, 1.0]])
    y = np.array([0.0, 1.0, 4.0, 9.0, 16.0, 25.0])
    xx = np.array([[0.5, 2.5, 4.5]])
    yy = np.array([[0.0, 1.0, 0.5]])

    first = fit_regression_grid(algorithm, {"n_estimators": 12}, X, y, xx, yy)
    second = fit_regression_grid(algorithm, {"n_estimators": 12}, X, y, xx, yy)

    assert first.shape == xx.shape
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("params", [{"n_estimators": 0}, {"n_estimators": 201}, {"n_estimators": True}, {"n_estimators": 3, "max_depth": 2}])
def test_tree_ensemble_regressors_reject_unbounded_or_unexpected_parameters(params):
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0]])
    y = np.array([0.0, 1.0, 4.0])
    grid = np.array([[0.5]])

    with pytest.raises(ValueError, match="Tree ensemble"):
        fit_regression_grid("random-forest-regressor", params, X, y, grid, grid)


def test_gaussian_process_returns_real_nonnegative_posterior_standard_deviation():
    X = np.array([[-1.0, 0.0], [-0.5, 0.5], [0.0, 0.0], [0.5, -0.5], [1.0, 0.0]])
    y = np.sin(X[:, 0] * np.pi)
    xx = np.array([[-2.0, 0.0, 2.0]])
    yy = np.zeros_like(xx)

    prediction, posterior_std = fit_regression_grid(
        "gaussian-process-regressor", {"alpha": 0.01}, X, y, xx, yy, return_uncertainty=True
    )

    assert posterior_std is not None
    assert prediction.shape == xx.shape
    assert posterior_std.shape == xx.shape
    assert np.isfinite(prediction).all()
    assert np.isfinite(posterior_std).all()
    assert (posterior_std >= 0).all()


@pytest.mark.parametrize("params", [{"alpha": 0}, {"alpha": 1.1}, {"alpha": True}, {"alpha": 0.01, "kernel": "linear"}])
def test_gaussian_process_rejects_invalid_regularization_parameters(params):
    X = np.array([[-1.0, 0.0], [0.0, 0.5], [1.0, 0.0]])
    y = np.array([0.0, 1.0, 0.0])
    grid = np.array([[0.5]])

    with pytest.raises(ValueError, match="Gaussian Process"):
        fit_regression_grid("gaussian-process-regressor", params, X, y, grid, grid, return_uncertainty=True)


def test_mlp_regressor_is_seeded_and_returns_finite_prediction_grid():
    X = np.array([[-1.0, 0.0], [-0.5, 0.5], [0.0, 0.0], [0.5, -0.5], [1.0, 0.0]])
    y = np.sin(X[:, 0] * np.pi)
    xx = np.array([[-0.8, 0.0, 0.8]])
    yy = np.zeros_like(xx)

    first = fit_regression_grid("mlp-regressor", {"hidden_layer_sizes": 8}, X, y, xx, yy)
    second = fit_regression_grid("mlp-regressor", {"hidden_layer_sizes": 8}, X, y, xx, yy)

    assert first.shape == xx.shape
    assert np.isfinite(first).all()
    np.testing.assert_array_equal(first, second)


@pytest.mark.parametrize("params", [{"hidden_layer_sizes": 0}, {"hidden_layer_sizes": 201}, {"hidden_layer_sizes": True}, {"hidden_layer_sizes": 8, "activation": "relu"}])
def test_mlp_regressor_rejects_invalid_architecture_parameters(params):
    X = np.array([[-1.0, 0.0], [0.0, 0.5], [1.0, 0.0]])
    y = np.array([0.0, 1.0, 0.0])
    grid = np.array([[0.5]])

    with pytest.raises(ValueError, match="MLP Regressor"):
        fit_regression_grid("mlp-regressor", params, X, y, grid, grid)


@pytest.mark.parametrize("dataset_name", ["diabetes", "diabetes-full"])
def test_bundled_diabetes_presets_preserve_legacy_seeded_sampling_and_targets(dataset_name):
    raw = load_diabetes(scaled=True)
    expected_X = raw.data[:, [2, 8]] if dataset_name == "diabetes" else raw.data
    expected_indices = np.random.RandomState(42).choice(len(raw.target), 37, replace=False)

    X, y = make_regression_dataset(dataset_name, n_samples=37, noise=0.0)

    assert X.shape == (37, expected_X.shape[1])
    np.testing.assert_array_equal(X, expected_X[expected_indices])
    np.testing.assert_array_equal(y, raw.target[expected_indices])
    np.testing.assert_array_equal(
        make_regression_dataset(dataset_name, n_samples=37, noise=5.0)[0], X,
    )


@pytest.mark.parametrize("algorithm", ["linear-regression", "svr-rbf", "random-forest-regressor"])
def test_diabetes_visualization_projection_matches_legacy_pipeline(algorithm):
    X, _ = make_regression_dataset("diabetes-full", n_samples=60, noise=0.0)
    expected, expected_metadata = VisualizationPipeline().process(X, algorithm)

    actual, metadata = prepare_regression_visualization_features(X, algorithm, "diabetes-full")

    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(metadata["explained_variance_ratio"], expected_metadata["explained_variance_ratio"], rtol=0, atol=1e-12)
    assert metadata["total_variance_explained"] == expected_metadata["total_variance_explained"]
    assert metadata["original_features"] == 10
    assert metadata["displayed_dimensions"] == 2
    assert metadata["pca_applied"] is True
    assert metadata["scaled"] is True
    assert metadata["feature_names"] == ["Principal component 1", "Principal component 2"]


@pytest.mark.parametrize("n_samples", [1, 443, True])
def test_bundled_diabetes_rejects_sample_counts_outside_legacy_visualization_bounds(n_samples):
    with pytest.raises(ValueError, match="between 2 and 442"):
        make_regression_dataset("diabetes", n_samples=n_samples, noise=0.0)


@pytest.mark.parametrize("dataset_name", ["sine", "diabetes", "diabetes-full"])
def test_shared_regression_metrics_match_legacy_five_fold_evaluation(dataset_name):
    n_samples = 60
    noise = 0.3 if dataset_name == "sine" else 0.0
    if dataset_name == "sine":
        rng = np.random.RandomState(42)
        X = rng.uniform(-5, 5, (n_samples, 2))
        y = np.sin(X[:, 0]) * np.cos(X[:, 1]) + rng.randn(n_samples) * noise
    else:
        raw = load_diabetes(scaled=True)
        expected_X = raw.data[:, [2, 8]] if dataset_name == "diabetes" else raw.data
        indices = np.random.RandomState(42).choice(len(raw.target), n_samples, replace=False)
        X, y = expected_X[indices], raw.target[indices]
    params = {"alpha": 0.75}
    legacy_model = REGRESSION_ALGORITHMS["ridge"](params)
    expected = cross_val_predict(
        legacy_model, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42)
    )

    actual = compute_regression_metrics(
        "ridge", params, dataset_name, noise=noise, n_samples=n_samples
    )

    residuals = y - expected
    mse = mean_squared_error(y, expected)
    assert actual["r2"] == pytest.approx(r2_score(y, expected))
    assert actual["mse"] == pytest.approx(mse)
    assert actual["rmse"] == pytest.approx(np.sqrt(mse))
    assert actual["mae"] == pytest.approx(mean_absolute_error(y, expected))
    np.testing.assert_allclose(actual["actual"], y, rtol=0, atol=0)
    np.testing.assert_allclose(actual["predicted"], expected, rtol=0, atol=0)
    np.testing.assert_allclose(actual["residuals"], residuals, rtol=0, atol=0)


@pytest.mark.parametrize("n_samples", [9, 1001, True])
def test_shared_regression_metrics_reject_unbounded_or_invalid_sample_counts(n_samples):
    with pytest.raises(ValueError, match="between 10 and 1,000"):
        compute_regression_metrics("ridge", {"alpha": 1.0}, "sine", n_samples=n_samples)


def test_shared_regression_metrics_bound_knn_neighbors_to_smallest_training_fold():
    with pytest.raises(ValueError, match="number of training rows"):
        compute_regression_metrics(
            "knn-regressor", {"n_neighbors": 9}, "sine", noise=0.0, n_samples=10
        )


@pytest.mark.parametrize("dataset_name", ["sine", "diabetes"])
def test_shared_regression_learning_curve_matches_legacy_fold_computation(dataset_name):
    n_samples = 50
    noise = 0.2 if dataset_name == "sine" else 0.0
    X, y = make_regression_dataset(dataset_name, n_samples=n_samples, noise=noise)
    order = np.random.RandomState(42).permutation(len(X))
    expected_sizes, expected_train, expected_validation = [], [], []
    for fraction in np.linspace(0.1, 1.0, 10):
        size = min(len(X), max(10, int(len(X) * fraction)))
        expected_sizes.append(size)
        subset = order[:size]
        splitter = KFold(n_splits=min(5, size), shuffle=True, random_state=42)
        train_scores, validation_scores = [], []
        for train_indices, validation_indices in splitter.split(X[subset]):
            model = REGRESSION_ALGORITHMS["ridge"]({"alpha": 0.75})
            model.fit(X[subset][train_indices], y[subset][train_indices])
            train_scores.append(r2_score(y[subset][train_indices], model.predict(X[subset][train_indices])))
            validation_scores.append(r2_score(y[subset][validation_indices], model.predict(X[subset][validation_indices])))
        expected_train.append(np.mean(train_scores))
        expected_validation.append(np.mean(validation_scores))

    actual = compute_regression_learning_curve_from_data("ridge", {"alpha": 0.75}, X, y)

    assert actual["train_sizes"] == expected_sizes
    np.testing.assert_allclose(actual["train_scores"], expected_train, rtol=0, atol=0)
    np.testing.assert_allclose(actual["validation_scores"], expected_validation, rtol=0, atol=0)


@pytest.mark.parametrize("dataset_name", ["sine", "diabetes"])
def test_shared_regression_cross_validation_matches_legacy_fold_computation(dataset_name):
    noise = 0.2 if dataset_name == "sine" else 0.0
    X, y = make_regression_dataset(dataset_name, n_samples=60, noise=noise)
    expected = []
    for fold_index, (train_indices, test_indices) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(X), 1):
        model = REGRESSION_ALGORITHMS["ridge"]({"alpha": 0.75})
        model.fit(X[train_indices], y[train_indices])
        prediction = model.predict(X[test_indices])
        expected.append({"fold": fold_index, "r2": r2_score(y[test_indices], prediction), "mse": mean_squared_error(y[test_indices], prediction)})

    actual = compute_regression_cross_validation_from_data("ridge", {"alpha": 0.75}, X, y, n_folds=5)

    assert [fold["fold"] for fold in actual["folds"]] == [fold["fold"] for fold in expected]
    np.testing.assert_allclose([fold["r2"] for fold in actual["folds"]], [fold["r2"] for fold in expected], rtol=0, atol=0)
    np.testing.assert_allclose([fold["mse"] for fold in actual["folds"]], [fold["mse"] for fold in expected], rtol=0, atol=0)
    assert actual["mean_r2"] == pytest.approx(np.mean([fold["r2"] for fold in expected]))
    assert actual["std_r2"] == pytest.approx(np.std([fold["r2"] for fold in expected]))


def test_fastapi_regression_evaluation_adapters_delegate_without_changing_legacy_response_shape():
    learning = compute_regression_learning_curve("ridge", {"alpha": 1}, "sine", noise=0.1, n_samples=40)
    cross_validation = compute_regression_cross_validation("ridge", {"alpha": 1}, "sine", 5, noise=0.1, n_samples=40)
    assert set(learning) == {"train_sizes", "train_scores", "validation_scores"}
    assert set(cross_validation) == {"folds", "mean_r2", "std_r2"}
    assert set(cross_validation["folds"][0]) == {"fold", "r2", "mse"}
