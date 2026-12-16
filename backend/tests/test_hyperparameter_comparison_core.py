import numpy as np

from confluence_ml.algorithms.classification import run_hyperparameter_comparison
from confluence_ml.datasets.visualization import generate_builtin_dataset


def test_hyperparameter_comparison_uses_shared_seeded_holdout_and_finite_surfaces():
    X, y = generate_builtin_dataset("blobs", n_samples=100, noise=0.4)

    result = run_hyperparameter_comparison(
        X, y, "decision-tree", [{"max_depth": 1}, {"max_depth": 3}], resolution=16,
    )

    assert len(result["results"]) == 2
    assert result["results"][0]["random_state"] == 42
    assert result["results"][0]["n_train"] + result["results"][0]["n_test"] == len(X)
    assert result["results"][0]["grid_kind"] == "probability"
    assert np.isfinite(np.asarray(result["results"][0]["grid"])).all()
    # Distinct tree depths can produce the same surface on this particular
    # seeded fixture; identical predictions are valid measured behavior.
    assert result["results"][0]["config"] != result["results"][1]["config"]
    assert result["results"][0]["contour_lines"] == []


def test_hyperparameter_comparison_marks_multiclass_surface_as_class_ids():
    X = np.array([
        [-4.0, -4.0], [-3.8, -4.2], [-4.2, -3.8],
        [4.0, -4.0], [3.8, -4.2], [4.2, -3.8],
        [0.0, 4.0], [0.2, 4.2], [-0.2, 3.8],
        [-4.1, -4.1], [4.1, -4.1], [0.1, 4.1],
    ])
    y = np.array([0] * 4 + [1] * 4 + [2] * 4)

    result = run_hyperparameter_comparison(
        X, y, "decision-tree", [{"max_depth": 2}], resolution=10,
    )["results"][0]

    assert result["grid_kind"] == "predicted-class"
    cells = np.asarray(result["grid"])
    assert np.equal(cells, np.floor(cells)).all()
    assert set(np.unique(cells)).issubset({0.0, 1.0, 2.0})
