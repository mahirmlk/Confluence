from __future__ import annotations

import pytest

from confluence_ml.algorithms.training_playground import (
    SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS,
    build_training_playground_frames,
)
from confluence_ml.datasets.visualization import generate_builtin_dataset


@pytest.mark.parametrize(
    ("algorithm", "parameters"),
    [
        ("logistic-regression", {"n_epochs": 2}),
        ("mlp", {"max_epochs": 2, "hidden_layer_sizes": 6}),
        ("decision-tree", {"max_depth": 2}),
        ("knn", {"max_k": 2}),
        ("adaboost", {"n_estimators": 2}),
        ("gradient-boosting", {"n_estimators": 2}),
        ("random-forest", {"n_estimators": 2}),
    ],
)
def test_training_playground_frames_are_computed_and_bounded(algorithm, parameters):
    X, y = generate_builtin_dataset("blobs", n_samples=60, noise=0.2)

    frames = build_training_playground_frames(algorithm, X, y, parameters, resolution=12)

    assert algorithm in SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS
    assert len(frames) == parameters.get("n_epochs", parameters.get("max_epochs", parameters.get("max_depth", parameters.get("max_k", parameters.get("n_estimators")))))
    for frame in frames:
        assert frame["type"] == "frame"
        assert len(frame["grid"]) == 12
        assert all(len(row) == 12 for row in frame["grid"])
        assert frame["grid_kind"] == "probability"
        assert frame["class_count"] == 2
        assert all(0 <= value <= 1 for row in frame["grid"] for value in row)
        assert 0 <= frame["train_accuracy"] <= 1
        assert frame["grid_bounds"]["x_min"] < frame["grid_bounds"]["x_max"]
        if algorithm == "decision-tree":
            assert frame["tree"]["type"] in {"split", "leaf"}
            assert frame["tree"]["samples"] == len(X)


def test_training_playground_rejects_non_two_dimensional_input():
    X, y = generate_builtin_dataset("blobs", n_samples=20, noise=0.2)

    with pytest.raises(ValueError, match="exactly two displayed features"):
        build_training_playground_frames("decision-tree", X[:, :1], y, {"max_depth": 2}, resolution=12)


def test_multiclass_playback_marks_predicted_regions_instead_of_probability():
    X, y = generate_builtin_dataset("blobs-3class", n_samples=60, noise=0.2)

    frame = build_training_playground_frames("decision-tree", X, y, {"max_depth": 1}, resolution=12)[0]

    assert frame["grid_kind"] == "predicted-class"
    assert frame["class_count"] == 3
    assert {value for row in frame["grid"] for value in row} <= {0.0, 1.0, 2.0}
