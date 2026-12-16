from __future__ import annotations

import numpy as np
import pytest

from confluence_ml.algorithms.classification import iter_classification_race_from_data
from confluence_ml.datasets.visualization import generate_builtin_dataset


def test_race_uses_a_stratified_holdout_and_fitted_probability_surface():
    X, y = generate_builtin_dataset("blobs", n_samples=100, noise=0.2)

    result = next(iter_classification_race_from_data(X, y, ["logistic-regression"], resolution=12))

    assert result["n_train"] == 80
    assert result["n_test"] == 20
    assert result["random_state"] == 42
    assert result["grid_kind"] == "probability"
    assert result["class_count"] == 2
    assert np.isfinite(result["grid"]).all()
    assert np.asarray(result["grid"]).shape == (12, 12)
    assert 0 <= result["accuracy"] <= 1
    assert result["train_time"] >= 0
    assert result["pred_time"] >= 0


def test_multiclass_race_returns_predicted_class_ids_not_probabilities():
    X, y = generate_builtin_dataset("blobs-3class", n_samples=120, noise=0.2)

    result = next(iter_classification_race_from_data(X, y, ["decision-tree"], resolution=10))

    assert result["grid_kind"] == "predicted-class"
    assert result["class_count"] == 3
    assert set(np.unique(result["grid"])) <= {0.0, 1.0, 2.0}


@pytest.mark.parametrize(
    ("algorithms", "resolution"),
    [(["logistic-regression", "logistic-regression"], 12), (["not-an-algorithm"], 12), (["decision-tree"], 9)],
)
def test_race_rejects_invalid_algorithm_or_resolution(algorithms, resolution):
    X, y = generate_builtin_dataset("blobs", n_samples=60, noise=0.2)

    with pytest.raises(ValueError):
        next(iter_classification_race_from_data(X, y, algorithms, resolution=resolution))
