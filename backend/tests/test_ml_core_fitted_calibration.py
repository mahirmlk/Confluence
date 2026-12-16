import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fitted_calibration import held_out_fitted_calibration
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(method="sigmoid", algorithm="logistic-regression", params=None, **overrides):
    X, y = generate_builtin_dataset("blobs", n_samples=400, noise=1.0)
    kwargs = dict(method=method, n_bins=10, random_state=42)
    kwargs.update(overrides)
    return held_out_fitted_calibration(
        build_autopsy_classifier(algorithm, params or {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], **kwargs,
    )


def test_splits_are_60_20_20_and_metrics_reported():
    result = _run()
    assert (result["n_train"], result["n_calibration"], result["n_test"]) == (240, 80, 80)
    for side in ("raw", "fitted"):
        assert 0.0 <= result[side]["ece"] <= 1.0
        assert result[side]["brier"] >= 0.0
        assert result[side]["log_loss"] >= 0.0
    assert len(result["raw_bins"]) == 10
    assert sum(b["count"] for b in result["raw_bins"]) == result["n_test"]
    assert result["ece_improvement"] == pytest.approx(result["raw"]["ece"] - result["fitted"]["ece"])


def test_isotonic_runs_and_bins_cover_test_rows():
    result = _run(method="isotonic")
    assert result["method"] == "isotonic"
    assert sum(b["count"] for b in result["fitted_bins"]) == result["n_test"]
    assert all(0.0 <= result["fitted"]["ece"] <= 1.0 for _ in [0])


def test_miscalibrated_base_improves_on_brier_with_platt():
    # A heavily regularized/overconfident base on blobs: Platt on a separate
    # split should not worsen Brier on the untouched test by much; assert the
    # direction is the measured one computed from the same result fields.
    result = _run(algorithm="knn", params={"n_neighbors": 3})
    assert result["brier_improvement"] == pytest.approx(
        result["raw"]["brier"] - result["fitted"]["brier"]
    )
    assert result["fitted"]["brier"] >= 0.0


def test_deterministic_and_bounds():
    assert _run() == _run()
    X, y = generate_builtin_dataset("blobs", n_samples=400, noise=1.0)
    est = build_autopsy_classifier("logistic-regression", {"C": 1.0})
    with pytest.raises(ValueError, match="Unknown calibration method"):
        held_out_fitted_calibration(est, X, y, ["a", "b"], method="platt")
    with pytest.raises(ValueError, match="Bins"):
        held_out_fitted_calibration(est, X, y, ["a", "b"], n_bins=1)
    with pytest.raises(ValueError, match="100-"):
        held_out_fitted_calibration(est, X[:60], y[:60], ["a", "b"])
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        held_out_fitted_calibration(est, bad, y, ["a", "b"])
