import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.partial_dependence import held_out_partial_dependence
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _blobs():
    return generate_builtin_dataset("blobs", n_samples=200, noise=0.5)


def test_pdp_is_the_mean_of_ice_curves_and_rises_with_the_feature():
    X, y = _blobs()
    result = held_out_partial_dependence(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], 0, random_state=42,
    )
    assert result["score_semantics"] == "predicted_probability_class_1"
    assert result["n_train"] == 150 and result["n_test"] == 50
    assert len(result["grid_values"]) == 10
    assert len(result["ice_curves"]) == 50
    assert all(len(row) == 10 for row in result["ice_curves"])
    ice_mean = np.mean(result["ice_curves"], axis=0)
    assert np.allclose(result["pdp_values"], ice_mean)
    assert np.allclose(result["ice_std"], np.std(result["ice_curves"], axis=0))
    # Positive class concentrates at higher Feature 1 in this fixture.
    assert result["pdp_values"][-1] > result["pdp_values"][0] + 0.3
    # Deterministic.
    again = held_out_partial_dependence(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], 0, random_state=42,
    )
    assert again == result


def test_grid_comes_from_training_quantiles_within_train_range():
    X, y = _blobs()
    result = held_out_partial_dependence(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], 1, random_state=42, grid_points=8,
    )
    assert len(result["grid_values"]) == 8
    assert result["grid_values"] == sorted(result["grid_values"])
    assert min(result["grid_values"]) >= float(np.min(X[:, 1])) - 1e-9
    assert max(result["grid_values"]) <= float(np.max(X[:, 1])) + 1e-9


def test_decision_function_semantics_when_proba_unavailable():
    class _DecisionOnly:
        classes_ = np.array([0, 1])

        def fit(self, X, y):
            self._coef = np.array([1.0, -0.5])
            return self

        def decision_function(self, X):
            return X @ self._coef

        def predict(self, X):
            return (self.decision_function(X) > 0).astype(int)

    X, y = _blobs()
    result = held_out_partial_dependence(_DecisionOnly(), X, y, ["a", "b"], 0, random_state=42)
    assert result["score_semantics"] == "decision_function"
    assert any("not probabilities" in note for note in result["limitations"])


def test_rejects_multiclass_bad_index_and_bounds():
    X, y = generate_builtin_dataset("blobs-3class", n_samples=120, noise=1.0)
    with pytest.raises(ValueError, match="exactly the two classes"):
        held_out_partial_dependence(build_autopsy_classifier("logistic-regression", {"C": 1.0}), X, y, ["a", "b"], 0)

    X, y = _blobs()
    with pytest.raises(ValueError, match="feature_index"):
        held_out_partial_dependence(build_autopsy_classifier("logistic-regression", {"C": 1.0}), X, y, ["a", "b"], 5)
    with pytest.raises(ValueError, match="grid_points"):
        held_out_partial_dependence(build_autopsy_classifier("logistic-regression", {"C": 1.0}), X, y, ["a", "b"], 0, grid_points=3)
    bad = X.copy()
    bad[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        held_out_partial_dependence(build_autopsy_classifier("logistic-regression", {"C": 1.0}), bad, y, ["a", "b"], 0)
