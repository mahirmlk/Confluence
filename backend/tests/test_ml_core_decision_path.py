import numpy as np
from sklearn.datasets import make_blobs

from confluence_ml.algorithms.metrics import compute_decision_path_from_data


def test_shared_decision_path_returns_measured_tree_route_and_prediction():
    X, y = make_blobs(n_samples=72, centers=3, random_state=42)
    result = compute_decision_path_from_data("decision-tree", {"max_depth": 4}, X, y, [0.0, 0.0])

    assert result["model_type"] == "tree"
    assert isinstance(result["prediction"], int)
    assert 0 <= result["prediction"] < 3
    assert result["path"]
    assert result["path"][-1] == f"Leaf: class {result['prediction']}"
    assert all(isinstance(step, str) and len(step) <= 512 for step in result["path"])


def test_shared_decision_path_reports_linear_parameters_and_rejects_non_finite_inputs():
    X, y = make_blobs(n_samples=60, centers=2, random_state=42)
    result = compute_decision_path_from_data("logistic-regression", {"C": 1}, X, y, [0.0, 0.0])
    assert result["model_type"] == "linear"
    assert result["path"][-1] == f"Prediction: class {result['prediction']}"
    assert np.isfinite([result["prediction"]]).all()

    with np.testing.assert_raises_regex(ValueError, "finite"):
        compute_decision_path_from_data("decision-tree", {}, X, y, [float("nan"), 0.0])
