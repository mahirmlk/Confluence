import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from confluence_ml.algorithms.classification import (
    fit_logistic_probability_grid,
    prepare_logistic_visualization_features,
)
from confluence_ml.datasets.synthetic import make_blobs_dataset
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
