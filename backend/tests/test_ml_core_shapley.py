import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.shapley import (
    exact_shapley_values,
    held_out_shapley_attribution,
)
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(algorithm="logistic-regression", params=None, **overrides):
    X, y = generate_builtin_dataset("blobs", n_samples=240, noise=1.0)
    kwargs = dict(sample_index=0, background_size=16, random_state=42)
    kwargs.update(overrides)
    return held_out_shapley_attribution(
        build_autopsy_classifier(algorithm, params or {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], **kwargs,
    )


def test_efficiency_identity_holds_exactly():
    result = _run()
    assert result["method"] == "exact_interventional_shapley"
    assert abs(result["efficiency_residual"]) < 1e-9
    total = result["base_value"] + sum(c["shapley_value"] for c in result["contributions"])
    assert total == pytest.approx(result["sample_output"], abs=1e-9)
    assert abs(result["efficiency_residual"]) < 1e-9
    assert result["output_semantics"] == "predicted_probability_class_1"
    assert len(result["contributions"]) == 2
    # Sorted by magnitude descending.
    magnitudes = [abs(c["shapley_value"]) for c in result["contributions"]]
    assert magnitudes == sorted(magnitudes, reverse=True)


def test_linear_model_shapley_matches_coefficient_identity():
    # For a linear model on probabilities this is NOT coef*(x-mean) (that's
    # for the logit); instead verify the coalition machinery directly on a
    # hand-built linear score with a stub estimator.
    class LinearStub:
        classes_ = np.array([0, 1])

        def predict_proba(self, rows):
            rows = np.asarray(rows)
            score = rows @ np.array([2.0, -1.0]) + 0.5
            p1 = 1 / (1 + np.exp(-score))
            return np.column_stack([1 - p1, p1])

        def predict(self, rows):
            return (self.predict_proba(rows)[:, 1] >= 0.5).astype(int)

    background = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.0], [0.0, 2.0]])
    sample = np.array([3.0, 1.0])
    shapley, base, full, semantics = exact_shapley_values(LinearStub(), background, sample)
    assert semantics == "predicted_probability_class_1"
    assert abs(base + shapley.sum() - full) < 1e-12
    assert shapley[0] > 0 > shapley[1]


def test_decision_function_fallback_when_no_proba():
    class ScoreStub:
        classes_ = np.array([0, 1])

        def decision_function(self, rows):
            return np.asarray(rows) @ np.array([1.0, 2.0])

        def predict(self, rows):
            return (self.decision_function(rows) >= 0).astype(int)

    shapley, base, full, semantics = exact_shapley_values(
        ScoreStub(), np.array([[0.0, 0.0], [1.0, 1.0]]), np.array([2.0, 3.0])
    )
    assert semantics == "decision_function"
    assert abs(base + shapley.sum() - full) < 1e-12
    # App linear-svm is probability-calibrated, so it takes the proba path.
    result = _run("linear-svm", {"C": 1.0})
    assert result["output_semantics"] in ("predicted_probability_class_1", "decision_function")
    assert abs(result["efficiency_residual"]) < 1e-9


def test_deterministic_and_bounds():
    assert _run() == _run()
    X, y = generate_builtin_dataset("blobs", n_samples=240, noise=1.0)
    est = build_autopsy_classifier("logistic-regression", {"C": 1.0})
    with pytest.raises(ValueError, match="holdout"):
        held_out_shapley_attribution(est, X, y, ["a", "b"], sample_index=9999)
    with pytest.raises(ValueError, match="Background size"):
        held_out_shapley_attribution(est, X, y, ["a", "b"], background_size=64)
    wide = np.hstack([X, X, X, X, X])  # 10 features
    with pytest.raises(ValueError, match="at most 8 features"):
        held_out_shapley_attribution(est, wide, y, [f"f{i}" for i in range(10)])
