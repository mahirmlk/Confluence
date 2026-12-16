import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from confluence_ml.algorithms.classification import (
    CLASSIFICATION_ALGORITHM_NAMES,
    build_classification_estimator,
    fit_logistic_probability_grid,
    prepare_logistic_visualization_features,
    run_uploaded_classification_visualization,
    run_synthetic_classification_visualization,
)
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid
from app.algorithms.classification import (
    CLASSIFICATION_ALGORITHMS,
    fit_and_predict_grid,
)
from app.algorithms.datasets import generate_dataset
from app.grid import extract_contours
from app.pipeline import VisualizationPipeline, run_pipeline


ROOT = Path(__file__).resolve().parents[2]
FIXTURE = Path(__file__).parent / "fixtures" / "ml_core_blobs_logistic.json"


@pytest.mark.parametrize("algorithm,params", [
    ("rbf-svm", {"C": 1}), ("linear-svm", {"C": 1}), ("poly-svm", {"C": 1, "degree": 3}),
    ("extra-trees", {"n_estimators": 8}), ("adaboost", {"n_estimators": 8}),
    ("gradient-boosting", {"n_estimators": 8}), ("qda", {"reg_param": 0.01}),
    ("gp-classifier", {"length_scale": 1}), ("perceptron", {"alpha": 0.0001}),
    ("mlp", {"hidden_layer_sizes": 16}),
])
def test_synthetic_classifier_visualization_matches_legacy_pipeline(algorithm, params):
    n_samples, noise, resolution = 30, 0.4, 12
    actual = run_synthetic_classification_visualization(
        n_samples, noise, algorithm, params, resolution,
    )
    X, y = generate_dataset("blobs", n_samples=n_samples, noise=noise)
    pipeline = VisualizationPipeline()
    expected_points, _metadata = pipeline.process(X, algorithm)
    bounds = compute_grid_bounds(expected_points)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
    expected_grid, _model = fit_and_predict_grid(algorithm, params, expected_points, y, xx, yy)

    np.testing.assert_allclose(actual["points_x"], expected_points, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(actual["points_y"], y)
    np.testing.assert_allclose(actual["grid"], expected_grid, rtol=1e-10, atol=1e-12)


def test_extracted_slice_matches_frozen_native_reference():
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    X, y = make_blobs_dataset(
        n_samples=expected["n_samples"], noise=expected["noise"]
    )
    xx = np.asarray(expected["grid_x"])
    yy = np.asarray(expected["grid_y"])

    grid, model = fit_logistic_probability_grid({"C": 1.0}, X, y, xx, yy)

    np.testing.assert_allclose(X, expected["X"], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(y, expected["y"])
    np.testing.assert_array_equal(model.classes_, expected["class_order"])
    np.testing.assert_allclose(
        grid, expected["probability_grid"], rtol=1e-10, atol=1e-12
    )


@pytest.mark.parametrize("dataset_name,class_count", [("blobs-3class", 3), ("blobs-4class", 4)])
def test_shared_visualizer_preserves_seeded_multiclass_prediction_indices(dataset_name, class_count):
    X, y = generate_builtin_dataset(dataset_name, n_samples=120, noise=0.5)
    result = run_uploaded_classification_visualization(
        X, y, "gaussian-nb", {"var_smoothing": 1e-9}, resolution=24, minimum_resolution=10,
    )
    assert X.shape == (120, 2)
    assert set(np.unique(y)) == set(range(class_count))
    assert set(np.unique(result["grid"])) <= set(range(class_count))
    assert np.asarray(result["grid"]).shape == (24, 24)


def test_existing_backend_api_delegates_blobs_and_logistic_slice():
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    X, y = generate_dataset(
        expected["dataset"],
        n_samples=expected["n_samples"],
        noise=expected["noise"],
    )
    xx = np.asarray(expected["grid_x"])
    yy = np.asarray(expected["grid_y"])

    assert set(CLASSIFICATION_ALGORITHMS) >= {"logistic-regression", "knn"}
    grid, model = fit_and_predict_grid(
        "logistic-regression", {"C": 1.0}, X, y, xx, yy
    )

    np.testing.assert_allclose(X, expected["X"], rtol=0.0, atol=1e-12)
    np.testing.assert_array_equal(y, expected["y"])
    np.testing.assert_array_equal(model.classes_, expected["class_order"])
    np.testing.assert_allclose(
        grid, expected["probability_grid"], rtol=1e-10, atol=1e-12
    )


def test_shared_classifier_registry_preserves_all_existing_algorithm_constructors():
    expected_types = {
        "logistic-regression": "LogisticRegression",
        "knn": "KNeighborsClassifier",
        "decision-tree": "DecisionTreeClassifier",
        "rbf-svm": "SVC",
        "linear-svm": "SVC",
        "poly-svm": "SVC",
        "random-forest": "RandomForestClassifier",
        "extra-trees": "ExtraTreesClassifier",
        "adaboost": "AdaBoostClassifier",
        "gradient-boosting": "GradientBoostingClassifier",
        "gaussian-nb": "GaussianNB",
        "qda": "QuadraticDiscriminantAnalysis",
        "gp-classifier": "GaussianProcessClassifier",
        "perceptron": "CalibratedClassifierCV",
        "mlp": "MLPClassifier",
    }
    assert set(CLASSIFICATION_ALGORITHMS) == set(CLASSIFICATION_ALGORITHM_NAMES) == set(expected_types)
    models = {name: build_classification_estimator(name, {}) for name in expected_types}
    assert {name: type(model).__name__ for name, model in models.items()} == expected_types
    assert all(hasattr(model, "predict_proba") for model in models.values())
    assert models["logistic-regression"].get_params()["max_iter"] == 1000
    assert models["rbf-svm"].get_params()["kernel"] == "rbf"
    assert models["linear-svm"].get_params()["kernel"] == "linear"
    assert models["poly-svm"].get_params()["degree"] == 3
    assert models["random-forest"].get_params()["n_estimators"] == 100
    assert models["adaboost"].get_params()["n_estimators"] == 50
    assert models["gp-classifier"].get_params()["max_iter_predict"] == 200
    assert models["perceptron"].get_params()["cv"] == 3
    assert models["mlp"].get_params()["hidden_layer_sizes"] == (100,)


def test_extracted_uploaded_svm_uses_the_shared_classifier_constructor():
    X, y = make_blobs_dataset(n_samples=60, noise=0.35)
    result = run_uploaded_classification_visualization(
        X, y, "linear-svm", {"C": 1.0}, resolution=20
    )
    grid = np.asarray(result["grid"])
    assert grid.shape == (20, 20)
    assert np.isfinite(grid).all()
    assert np.all((grid >= 0.0) & (grid <= 1.0))


@pytest.mark.parametrize("dataset_name", ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"])
def test_seeded_synthetic_classification_fixtures_use_shared_classifier_visualizer(dataset_name):
    X, y = generate_builtin_dataset(dataset_name, n_samples=120, noise=0.3)
    first = run_uploaded_classification_visualization(
        X, y, "gaussian-nb", {"var_smoothing": 1e-9}, 30,
        minimum_resolution=10,
    )
    second = run_uploaded_classification_visualization(
        X, y, "gaussian-nb", {"var_smoothing": 1e-9}, 30,
        minimum_resolution=10,
    )

    assert set(np.unique(y)) == {0, 1}
    assert first["grid"] == second["grid"]
    assert np.asarray(first["grid"]).shape == (30, 30)
    assert np.isfinite(first["grid"]).all()
    assert np.all((np.asarray(first["grid"]) >= 0.0) & (np.asarray(first["grid"]) <= 1.0))


def test_local_preview_preprocessing_matches_public_visualization_pipeline():
    X, y = make_blobs_dataset(n_samples=100, noise=0.5)
    pipeline = VisualizationPipeline()
    expected, metadata = pipeline.process(X, "logistic-regression")
    actual = prepare_logistic_visualization_features(X)

    np.testing.assert_allclose(actual, expected, rtol=0.0, atol=1e-14)
    assert metadata["scaled"] is True
    assert metadata["pca_applied"] is False

    resolution = 40
    native = run_pipeline(
        X, y, "logistic-regression", {"C": 1.0}, fit_and_predict_grid,
        resolution=resolution, dataset_name="blobs",
    )
    bounds = compute_grid_bounds(actual)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
    local_grid, _ = fit_logistic_probability_grid({"C": 1.0}, actual, y, xx, yy)
    local_contours = extract_contours(local_grid, threshold=0.5)

    np.testing.assert_allclose(native["points_x"], actual, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(native["grid"], local_grid, rtol=1e-12, atol=1e-13)
    np.testing.assert_allclose(native["contour_lines"], local_contours, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(list(native["grid_bounds"].values()), bounds, rtol=0.0, atol=1e-14)
    assert native["metadata"]["scaled"] is True
    assert native["metadata"]["class_names"] == ["Class 0", "Class 1"]


def test_importing_the_core_slice_has_no_server_or_unrelated_runtime_imports():
    script = """
import sys
import importlib.abc

class BlockOptionalPandas(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'pandas' or fullname.startswith('pandas.'):
            raise ModuleNotFoundError('pandas intentionally blocked by import audit')

sys.meta_path.insert(0, BlockOptionalPandas())
from confluence_ml.algorithms.classification import fit_logistic_probability_grid
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid
X, y = make_blobs_dataset(n_samples=12, noise=0.5)
import numpy as np
xx, yy = np.meshgrid(np.array([-2., 0., 2.]), np.array([-2., 0., 2.]))
fit_logistic_probability_grid({'C': 1.0}, X, y, xx, yy)
forbidden = ('fastapi', 'backend.app.routers', 'pandas', 'skimage', 'umap')
loaded = sorted(name for name in sys.modules if any(name == item or name.startswith(item + '.') for item in forbidden))
assert not loaded, loaded
unrelated = ('sklearn.ensemble', 'sklearn.neighbors', 'sklearn.tree', 'sklearn.naive_bayes', 'sklearn.gaussian_process', 'sklearn.neural_network')
loaded_estimators = sorted(name for name in sys.modules if any(name == item or name.startswith(item + '.') for item in unrelated))
assert not loaded_estimators, loaded_estimators
# scikit-learn 1.6.1's linear_model package imports sklearn.svm internally;
# this is upstream package initialization, not an ml-core or backend import.
assert 'sklearn.svm' in sys.modules
"""
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join(
        [str(ROOT / "packages" / "ml-core" / "src"), env.get("PYTHONPATH", "")]
    )
    subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
