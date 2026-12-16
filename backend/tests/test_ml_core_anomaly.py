import numpy as np
import pytest

from confluence_ml.algorithms.anomaly import held_out_anomaly_diagnostics
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(detector="isolation-forest", **overrides):
    X, _y = generate_builtin_dataset("blobs", n_samples=400, noise=1.0)
    kwargs = dict(contamination=0.1, n_anomalies=24, random_state=42)
    kwargs.update(overrides)
    return held_out_anomaly_diagnostics(X, ["Feature 1", "Feature 2"], detector=detector, **kwargs)


def test_all_detectors_rank_planted_anomalies_above_normals():
    for detector in ("isolation-forest", "lof", "one-class-svm"):
        result = _run(detector)
        assert result["roc_auc"] > 0.85, f"{detector} roc_auc {result['roc_auc']}"
        assert result["average_precision"] > 0.5
        assert result["n_train"] == 280
        assert result["n_planted_anomalies"] == 24
        assert result["confusion"]["tp"] + result["confusion"]["fn"] == 24


def test_threshold_comes_from_train_quantile_not_holdout():
    result = _run()
    rows = result["rows"]
    for row in rows:
        assert row["predicted_anomaly"] == (row["score"] >= result["threshold"])
    # Deterministic.
    assert _run() == result


def test_invalid_inputs_rejected():
    X, _y = generate_builtin_dataset("blobs", n_samples=120, noise=1.0)
    with pytest.raises(ValueError, match="Unknown detector"):
        held_out_anomaly_diagnostics(X, ["a", "b"], detector="elliptic-envelope")
    with pytest.raises(ValueError, match="Contamination"):
        held_out_anomaly_diagnostics(X, ["a", "b"], contamination=0.9)
    with pytest.raises(ValueError, match="rows"):
        held_out_anomaly_diagnostics(X[:40], ["a", "b"])
    bad = X.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        held_out_anomaly_diagnostics(bad, ["a", "b"])
