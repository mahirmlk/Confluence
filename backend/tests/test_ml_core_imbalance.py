import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.imbalance import held_out_imbalance_diagnostics
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _moons():
    return generate_builtin_dataset("moons", n_samples=240, noise=1.0)


def _run(**overrides):
    X, y = _moons()
    kwargs = dict(
        target_prevalence=0.15,
        resampling="undersample-majority",
        threshold=0.5,
        cost_false_positive=1.0,
        cost_false_negative=5.0,
        random_state=42,
    )
    kwargs.update(overrides)
    return held_out_imbalance_diagnostics(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], **kwargs,
    )


def test_undersampling_hits_target_prevalence_on_train_only():
    result = _run()
    assert result["adjusted_train_prevalence"] == pytest.approx(0.15, abs=0.01)
    counts = result["train_class_counts_adjusted"]
    assert counts["1"] + counts["0"] == result["n_train_adjusted"]
    assert result["n_train_adjusted"] < result["n_train_original"]
    # Holdout prevalence is untouched by the adjustment.
    assert result["test_prevalence"] == pytest.approx(0.5, abs=0.05)
    assert result["score_semantics"] == "predicted_probability_class_1"
    assert 0.0 <= result["pr_auc_average_precision"] <= 1.0
    assert 0.0 <= result["roc_auc"] <= 1.0


def test_cost_matrix_identity_and_sweep_monotonicity():
    result = _run()
    metrics = result["metrics_at_threshold"]
    (tn, fp), (fn, tp) = metrics["confusion_matrix"]
    assert metrics["cost_total"] == pytest.approx(fp * 1.0 + fn * 5.0)
    assert metrics["cost_per_sample"] == pytest.approx(metrics["cost_total"] / result["n_test"])
    recalls = [row["recall"] for row in result["threshold_sweep"]]
    assert recalls == sorted(recalls, reverse=True)
    assert len(result["threshold_sweep"]) == 9
    # Deterministic.
    assert _run() == result


def test_oversampling_duplicates_minority_to_reach_prevalence():
    result = _run(resampling="oversample-minority")
    assert result["adjusted_train_prevalence"] == pytest.approx(0.15, abs=0.01)
    assert result["n_train_adjusted"] > result["n_train_original"]


def test_none_strategy_keeps_original_training_rows():
    result = _run(resampling="none")
    assert result["n_train_adjusted"] == result["n_train_original"]
    assert result["adjusted_train_prevalence"] == pytest.approx(result["original_train_prevalence"])


def test_class_weight_balanced_runs_and_rejects_unsupported_estimators():
    result = _run(resampling="none", class_weight="balanced")
    assert result["class_weight"] == "balanced"

    class _NoClassWeight:
        classes_ = np.array([0, 1])

        def get_params(self, deep=True):
            return {}

        def set_params(self, **params):
            return self

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.tile(np.array([0.5, 0.5]), (len(X), 1))

        def predict(self, X):
            return np.zeros(len(X), dtype=int)

    X, y = _moons()
    with pytest.raises(ValueError, match="class_weight"):
        held_out_imbalance_diagnostics(
            _NoClassWeight(), X, y, ["a", "b"], class_weight="balanced", random_state=42,
        )


def test_rejects_bad_prevalence_strategy_threshold_and_costs():
    X, y = _moons()
    estimator = lambda: build_autopsy_classifier("logistic-regression", {"C": 1.0})
    with pytest.raises(ValueError, match="target_prevalence"):
        held_out_imbalance_diagnostics(estimator(), X, y, ["a", "b"], target_prevalence=0.01)
    with pytest.raises(ValueError, match="resampling"):
        held_out_imbalance_diagnostics(estimator(), X, y, ["a", "b"], resampling="smote-ish")
    with pytest.raises(ValueError, match="threshold"):
        held_out_imbalance_diagnostics(estimator(), X, y, ["a", "b"], threshold=0.99)
    with pytest.raises(ValueError, match="cost_false_negative"):
        held_out_imbalance_diagnostics(estimator(), X, y, ["a", "b"], cost_false_negative=0)
    X3, y3 = generate_builtin_dataset("blobs-3class", n_samples=120, noise=1.0)
    with pytest.raises(ValueError, match="exactly the two classes"):
        held_out_imbalance_diagnostics(estimator(), X3, y3, ["a", "b"])
