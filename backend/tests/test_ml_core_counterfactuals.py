import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.counterfactuals import held_out_counterfactual
from confluence_ml.datasets.visualization import generate_builtin_dataset


class _AlwaysZero:
    """Estimator stub: never flips, exposing the no-flip search path."""

    classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.zeros(len(X), dtype=int)

    def predict_proba(self, X):
        return np.tile(np.array([0.9, 0.1]), (len(X), 1))


class _NoProba:
    classes_ = np.array([0, 1])

    def fit(self, X, y):
        self._mean = X.mean(axis=0)
        return self

    def predict(self, X):
        # Predict by nearest class centroid along feature 0 only.
        return (X[:, 0] > self._mean[0]).astype(int)


def _moons():
    return generate_builtin_dataset("moons", n_samples=160, noise=1.0)


def test_counterfactual_flips_first_misclassified_with_minimal_single_feature_change():
    X, y = _moons()
    result = held_out_counterfactual(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], random_state=42,
    )
    assert result["status"] == "found"
    assert result["found"] is True
    assert result["n_train"] == 120 and result["n_test"] == 40
    sample = result["sample"]
    counterfactual = result["counterfactual"]
    assert sample["predicted_label"] != sample["true_label"]
    assert counterfactual["predicted_label"] == sample["true_label"]
    changed = counterfactual["changed_feature_index"]
    assert counterfactual["from"] == sample["features"][changed]
    assert counterfactual["to"] == counterfactual["features"][changed]
    # Every other feature is unchanged.
    for index, (before, after) in enumerate(zip(sample["features"], counterfactual["features"])):
        if index != changed:
            assert before == after
    assert counterfactual["normalized_distance"] > 0
    # Deterministic: same inputs, same result.
    again = held_out_counterfactual(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], random_state=42,
    )
    assert again == result


def test_immutable_feature_is_never_changed():
    X, y = _moons()
    unrestricted = held_out_counterfactual(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], random_state=42,
    )
    changed = unrestricted["counterfactual"]["changed_feature_index"]
    restricted = held_out_counterfactual(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"],
        immutable_feature_index=changed, random_state=42,
    )
    if restricted["found"]:
        assert restricted["counterfactual"]["changed_feature_index"] != changed
        assert restricted["sample"]["features"][changed] == restricted["counterfactual"]["features"][changed]


def test_no_flip_reports_best_attempt_without_inventing_success():
    X, y = _moons()
    result = held_out_counterfactual(_AlwaysZero(), X, y, ["Feature 1", "Feature 2"], random_state=42)
    assert result["status"] == "no-single-feature-flip"
    assert result["found"] is False
    assert result["counterfactual"] is None
    assert result["n_misclassified"] > 0
    assert result["best_attempt"] is not None
    assert result["best_attempt"]["probability_desired_class"] == pytest.approx(0.1)


def test_estimator_without_predict_proba_still_searches_by_prediction():
    X, y = _moons()
    result = held_out_counterfactual(_NoProba(), X, y, ["Feature 1", "Feature 2"], random_state=42)
    assert result["sample"]["probability_true_class"] is None
    if result["found"]:
        assert result["counterfactual"]["probability_desired_class"] is None
        assert result["counterfactual"]["predicted_label"] == result["sample"]["true_label"]


def test_rejects_multiclass_bounds_and_bad_immutable_index():
    X, y = generate_builtin_dataset("blobs-3class", n_samples=120, noise=1.0)
    with pytest.raises(ValueError, match="exactly the two classes"):
        held_out_counterfactual(build_autopsy_classifier("logistic-regression", {"C": 1.0}), X, y, ["a", "b"])

    X, y = _moons()
    with pytest.raises(ValueError, match="immutable_feature_index"):
        held_out_counterfactual(
            build_autopsy_classifier("logistic-regression", {"C": 1.0}),
            X, y, ["a", "b"], immutable_feature_index=7,
        )
    with pytest.raises(ValueError, match="candidate_count"):
        held_out_counterfactual(
            build_autopsy_classifier("logistic-regression", {"C": 1.0}),
            X, y, ["a", "b"], candidate_count=2,
        )
    with pytest.raises(ValueError, match="finite"):
        held_out_counterfactual(
            build_autopsy_classifier("logistic-regression", {"C": 1.0}),
            np.where(np.arange(len(X))[:, None] == 0, np.nan, X), y, ["a", "b"],
        )
