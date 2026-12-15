import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_pdp import held_out_multiclass_partial_dependence
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(dataset="blobs-3class", algorithm="logistic-regression", params=None, n_samples=400, **overrides):
    X, y = generate_builtin_dataset(dataset, n_samples=n_samples, noise=1.0)
    kwargs = dict(random_state=42, grid_points=10)
    kwargs.update(overrides)
    feature_index = kwargs.pop("feature_index", 0)
    return held_out_multiclass_partial_dependence(
        build_autopsy_classifier(algorithm, params or {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], feature_index=feature_index, **kwargs,
    )


def test_per_class_shapes_and_pdp_is_ice_mean():
    result = _run()
    assert result["method"] == "held_out_multiclass_partial_dependence"
    assert result["classes"] == [0, 1, 2]
    assert result["feature_index"] == 0
    assert len(result["grid_values"]) == 10
    assert len(result["per_class"]) == 3
    for entry in result["per_class"]:
        assert len(entry["pdp_values"]) == len(result["grid_values"])
        assert len(entry["ice_std"]) == len(result["grid_values"])
        assert len(entry["ice_curves"]) == result["n_test"]
        # PDP is exactly the mean of the ICE curves at every grid point.
        ice = np.array(entry["ice_curves"])
        assert np.allclose(ice.mean(axis=0), entry["pdp_values"])
        assert np.allclose(ice.std(axis=0), entry["ice_std"])
    assert result["score_semantics"] == "predicted_probability_per_class"


def test_probability_pdp_sums_to_one_per_grid_point():
    result = _run()
    for grid_pos in range(len(result["grid_values"])):
        total = sum(entry["pdp_values"][grid_pos] for entry in result["per_class"])
        assert total == pytest.approx(1.0, abs=1e-9)


def test_four_class_feature_one_and_determinism():
    first = _run(dataset="blobs-4class", n_samples=600, feature_index=1)
    assert first["classes"] == [0, 1, 2, 3]
    assert first["feature"] == "Feature 2"
    assert first == _run(dataset="blobs-4class", n_samples=600, feature_index=1)


def test_decision_function_semantics_without_proba():
    from sklearn.svm import SVC

    X, y = generate_builtin_dataset("blobs-3class", n_samples=300, noise=1.0)
    result = held_out_multiclass_partial_dependence(
        SVC(C=1.0, probability=False), X, y, ["Feature 1", "Feature 2"],
        feature_index=0, random_state=42, grid_points=8,
    )
    assert result["score_semantics"] == "decision_function_per_class"
    assert len(result["grid_values"]) == 8


def test_uploaded_pipeline_scaler_path():
    # Mapped-CSV route: scaling inside a Pipeline fits on train rows only
    # (kernel splits first), so raw-magnitude CSV features still work.
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = generate_builtin_dataset("blobs-3class", n_samples=400, noise=1.0)
    X_big = (np.asarray(X, dtype=float) * 100.0) + 500.0
    estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier("logistic-regression", {"C": 1.0}))])
    result = held_out_multiclass_partial_dependence(
        estimator, X_big, y, ["Feature 1", "Feature 2"], feature_index=0,
        random_state=42, grid_points=10,
    )
    assert result["classes"] == [0, 1, 2]
    assert result["score_semantics"] == "predicted_probability_per_class"
    for entry in result["per_class"]:
        ice = np.array(entry["ice_curves"])
        assert np.allclose(ice.mean(axis=0), entry["pdp_values"])
    for grid_pos in range(len(result["grid_values"])):
        assert sum(e["pdp_values"][grid_pos] for e in result["per_class"]) == pytest.approx(1.0, abs=1e-9)


def test_validation_rejects_binary_and_bad_params():
    X, y = generate_builtin_dataset("blobs", n_samples=300, noise=1.0)
    with pytest.raises(ValueError, match="at least three classes"):
        held_out_multiclass_partial_dependence(
            build_autopsy_classifier("logistic-regression", {"C": 1.0}),
            X, y, ["Feature 1", "Feature 2"], feature_index=0,
        )
    with pytest.raises(ValueError, match="grid_points"):
        _run(grid_points=3)
    with pytest.raises(ValueError, match="feature_index is outside"):
        _run(feature_index=7)
