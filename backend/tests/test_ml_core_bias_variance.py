import numpy as np
import pytest
from sklearn.datasets import make_classification

from confluence_ml.algorithms.bias_variance import bias_variance_decomposition
from confluence_ml.algorithms.classification import build_autopsy_classifier


def _data():
    X, y = make_classification(n_samples=240, n_features=2, n_informative=2, n_redundant=0,
                               n_classes=2, flip_y=0.05, random_state=7)
    return X, y


def test_decomposition_identities_and_determinism():
    X, y = _data()
    result = bias_variance_decomposition(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], n_bootstrap=8, random_state=42,
    )
    assert (result["n_train"], result["n_test"]) == (192, 48)
    assert len(result["trials"]) == 8
    assert len(result["bias2_points"]) == 48
    assert result["bias2"] >= 0.0
    assert result["variance"] >= 0.0
    recomposed = result["bias2"] + result["variance"] + result["residual"]
    assert recomposed == pytest.approx(result["mean_refit_brier"], abs=1e-9)
    assert result["mean_prediction_brier"] == pytest.approx(result["bias2"], abs=1e-9)
    again = bias_variance_decomposition(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], n_bootstrap=8, random_state=42,
    )
    assert again == result


def test_rejects_bad_inputs():
    X, y = _data()
    est = lambda: build_autopsy_classifier("logistic-regression", {"C": 1.0})
    with pytest.raises(ValueError, match="n_bootstrap"):
        bias_variance_decomposition(est(), X, y, ["a", "b"], n_bootstrap=2)
    with pytest.raises(ValueError, match="n_bootstrap"):
        bias_variance_decomposition(est(), X, y, ["a", "b"], n_bootstrap=64)
    with pytest.raises(ValueError, match="two classes"):
        bias_variance_decomposition(est(), X, np.zeros(len(y)), ["a", "b"], n_bootstrap=8)
    with pytest.raises(ValueError, match="finite"):
        X_bad = X.copy()
        X_bad[0, 0] = np.inf
        bias_variance_decomposition(est(), X_bad, y, ["a", "b"], n_bootstrap=8)
