import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_counterfactuals import (
    held_out_multiclass_counterfactual,
)
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(dataset="blobs-3class", algorithm="logistic-regression", params=None, n_samples=400, noise=1.0, **overrides):
    X, y = generate_builtin_dataset(dataset, n_samples=n_samples, noise=noise)
    kwargs = dict(random_state=42)
    kwargs.update(overrides)
    return held_out_multiclass_counterfactual(
        build_autopsy_classifier(algorithm, params or {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], **kwargs,
    )


def test_found_counterfactual_flips_first_misclassified_sample():
    # Heavily regularized LR on noisy blobs-3class deterministically
    # misclassifies holdout rows and admits a single-feature flip.
    result = _run(params={"C": 0.01}, noise=3.0)
    assert result["status"] == "found"
    assert result["found"] is True
    assert result["n_classes"] == 3
    assert result["classes"] == [0, 1, 2]
    assert result["n_misclassified"] >= 1
    sample = result["sample"]
    counterfactual = result["counterfactual"]
    assert sample["predicted_label"] != sample["true_label"]
    assert counterfactual["predicted_label"] == sample["true_label"]
    assert counterfactual["normalized_distance"] > 0
    # Exactly one feature differs from the original sample.
    changed = [
        i for i, (a, b) in enumerate(zip(sample["features"], counterfactual["features"]))
        if a != b
    ]
    assert changed == [counterfactual["changed_feature_index"]]
    assert result["best_attempt"] is None


def test_no_misclassified_holdout_sample_is_reported_honestly():
    result = _run()
    assert result["status"] == "no-misclassified-holdout-sample"
    assert result["found"] is False
    assert result["n_misclassified"] == 0
    assert result["sample"] is None
    assert result["counterfactual"] is None
    assert result["best_attempt"] is None


def test_immutable_feature_is_never_changed():
    result = _run(params={"C": 0.01}, noise=3.0, immutable_feature_index=1)
    assert result["immutable_feature_index"] == 1
    candidate = result["counterfactual"] or result["best_attempt"]
    if candidate is not None:
        assert candidate["changed_feature_index"] != 1


def test_determinism_and_four_class():
    first = _run(dataset="blobs-4class", params={"C": 0.01}, noise=3.0, n_samples=600)
    assert first["n_classes"] == 4
    assert first == _run(dataset="blobs-4class", params={"C": 0.01}, noise=3.0, n_samples=600)


def test_uploaded_pipeline_scaler_path():
    # Mapped-CSV route: scaling inside a Pipeline fits on train rows only
    # (kernel splits first), so raw-magnitude CSV features still flip.
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = generate_builtin_dataset("blobs-3class", n_samples=400, noise=3.0)
    X_big = (np.asarray(X, dtype=float) * 100.0) + 500.0
    estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier("logistic-regression", {"C": 0.01}))])
    result = held_out_multiclass_counterfactual(
        estimator, X_big, y, ["Feature 1", "Feature 2"],
        random_state=42,
    )
    assert result["status"] == "found"
    assert result["n_classes"] == 3
    sample = result["sample"]
    counterfactual = result["counterfactual"]
    assert counterfactual["predicted_label"] == sample["true_label"]
    changed = [
        i for i, (a, b) in enumerate(zip(sample["features"], counterfactual["features"]))
        if a != b
    ]
    assert changed == [counterfactual["changed_feature_index"]]
    # Immutable feature is respected through the pipeline too.
    blocked = held_out_multiclass_counterfactual(
        Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier("logistic-regression", {"C": 0.01}))]),
        X_big, y, ["Feature 1", "Feature 2"],
        immutable_feature_index=counterfactual["changed_feature_index"], random_state=42,
    )
    candidate = blocked["counterfactual"] or blocked["best_attempt"]
    if candidate is not None:
        assert candidate["changed_feature_index"] != counterfactual["changed_feature_index"]


def test_validation_rejects_binary_small_and_bad_index():
    X, y = generate_builtin_dataset("blobs", n_samples=300, noise=1.0)
    with pytest.raises(ValueError, match="at least three classes"):
        held_out_multiclass_counterfactual(
            build_autopsy_classifier("logistic-regression", {"C": 1.0}),
            X, y, ["Feature 1", "Feature 2"],
        )
    with pytest.raises(ValueError, match="at least 120 samples"):
        _run(n_samples=60)
    with pytest.raises(ValueError, match="outside the feature range"):
        _run(immutable_feature_index=5)
