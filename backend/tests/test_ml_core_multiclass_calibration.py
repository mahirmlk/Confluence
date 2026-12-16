import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_calibration import (
    held_out_multiclass_temperature_calibration,
)
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(dataset="blobs-3class", algorithm="logistic-regression", params=None, n_samples=450, **overrides):
    X, y = generate_builtin_dataset(dataset, n_samples=n_samples, noise=1.0)
    kwargs = dict(n_bins=10, random_state=42)
    kwargs.update(overrides)
    return held_out_multiclass_temperature_calibration(
        build_autopsy_classifier(algorithm, params or {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], **kwargs,
    )


def test_splits_classes_and_metrics_reported():
    result = _run()
    assert result["method"] == "temperature-scaling"
    assert result["n_classes"] == 3
    assert result["classes"] == [0, 1, 2]
    assert (result["n_train"], result["n_calibration"], result["n_test"]) == (270, 90, 90)
    for side in ("raw", "fitted"):
        assert result[side]["log_loss"] >= 0.0
        assert result[side]["brier"] >= 0.0
        assert 0.0 <= result[side]["accuracy"] <= 1.0
        assert 0.0 <= result[side]["macro_ovr_ece"] <= 1.0
        assert len(result[side]["per_class_ece"]) == 3
    assert len(result["raw_per_class_bins"]) == 3
    assert all(len(bins) == 10 for bins in result["raw_per_class_bins"])
    # Per-class bins cover every test row for each one-vs-rest target.
    for bins in result["raw_per_class_bins"]:
        assert sum(b["count"] for b in bins) == result["n_test"]
    assert result["log_loss_improvement"] == pytest.approx(
        result["raw"]["log_loss"] - result["fitted"]["log_loss"]
    )
    assert result["brier_improvement"] == pytest.approx(
        result["raw"]["brier"] - result["fitted"]["brier"]
    )


def test_temperature_never_worsens_calibration_nll_and_preserves_accuracy():
    result = _run()
    assert result["calibration_nll_fitted"] <= result["calibration_nll_raw"] + 1e-9
    assert 0.05 <= result["temperature"] <= 20.0
    # Temperature scaling divides scores before softmax: argmax is invariant.
    assert result["raw"]["accuracy"] == pytest.approx(result["fitted"]["accuracy"])
    assert "decision_function" in result["score_semantics"] or "pseudo-logits" in result["score_semantics"]


def test_four_class_dataset_and_determinism():
    first = _run(dataset="blobs-4class", n_samples=600)
    assert first["n_classes"] == 4
    assert first == _run(dataset="blobs-4class", n_samples=600)


def test_knn_pseudo_logit_path_runs():
    result = _run(algorithm="knn", params={"n_neighbors": 5})
    assert "pseudo-logits" in result["score_semantics"]
    assert result["calibration_nll_fitted"] <= result["calibration_nll_raw"] + 1e-9


def test_uploaded_pipeline_scaler_path():
    # Mapped-CSV route: scaling inside a Pipeline fits on train rows only
    # (kernel splits first), so raw-magnitude CSV features still work.
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = generate_builtin_dataset("blobs-3class", n_samples=450, noise=1.0)
    X_big = (np.asarray(X, dtype=float) * 100.0) + 500.0  # CSV-like raw magnitudes/offsets
    estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier("logistic-regression", {"C": 1.0}))])
    result = held_out_multiclass_temperature_calibration(
        estimator, X_big, y, ["Feature 1", "Feature 2"], n_bins=10, random_state=42,
    )
    assert result["n_classes"] == 3
    assert result["calibration_nll_fitted"] <= result["calibration_nll_raw"] + 1e-9
    assert result["raw"]["accuracy"] == pytest.approx(result["fitted"]["accuracy"])
    assert all(np.isfinite(result["raw"]["per_class_ece"]))


def test_validation_rejects_binary_and_small_inputs():
    X, y = generate_builtin_dataset("blobs", n_samples=300, noise=1.0)
    with pytest.raises(ValueError, match="at least three classes"):
        held_out_multiclass_temperature_calibration(
            build_autopsy_classifier("logistic-regression", {"C": 1.0}),
            X, y, ["Feature 1", "Feature 2"],
        )
    with pytest.raises(ValueError, match="150-"):
        _run(n_samples=120)
    with pytest.raises(ValueError, match="Bins"):
        _run(n_bins=1)
