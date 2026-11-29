"""Class names must describe the target IDs actually returned to the UI."""

import numpy as np
import pytest
from sklearn.datasets import load_breast_cancer

from app.algorithms.classification import fit_and_predict_grid
from app.datasets.classification import _load_breast_cancer, _load_breast_cancer_full
from app.pipeline import run_pipeline


@pytest.mark.parametrize(
    "dataset_name,loader",
    [
        ("breast-cancer", _load_breast_cancer),
        ("breast-cancer-full", _load_breast_cancer_full),
    ],
)
def test_breast_cancer_visualization_preserves_reference_class_semantics(dataset_name, loader):
    reference = load_breast_cancer()
    X, y = loader(n_samples=569, noise=0)
    np.testing.assert_array_equal(y, reference.target)
    result = run_pipeline(
        X, y, "decision-tree", {"max_depth": 3}, fit_and_predict_grid,
        resolution=10, dataset_name=dataset_name,
    )
    assert [name.lower() for name in result["metadata"]["class_names"]] == reference.target_names.tolist()
    np.testing.assert_array_equal(result["points_y"], reference.target)
