"""Numerical and input-contract checks for held-out shift diagnostics."""

import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.robustness import held_out_shift_diagnostics
from confluence_ml.datasets.synthetic import make_blobs_dataset


def _run(*, shift_kind="covariate", **overrides):
    X, y = make_blobs_dataset(n_samples=160, noise=0.8, n_classes=2)
    options = {
        "shift_kind": shift_kind,
        "shift_feature_index": 0,
        "shift_value": 1.5,
        "positive_prevalence": 0.75,
        "random_state": 42,
    }
    options.update(overrides)
    return held_out_shift_diagnostics(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], **options,
    )


def test_covariate_shift_is_deterministic_and_reports_training_binned_counts():
    first = _run()
    second = _run()
    assert first == second
    assert first["n_train"] + first["n_baseline"] == 160
    assert first["test_fraction"] == first["n_baseline"] / 160
    assert first["shifted_positive_prevalence"] == first["baseline_positive_prevalence"]
    assert len(first["baseline_scores"]) == len(first["shifted_scores"]) == first["n_baseline"]
    feature = first["feature_distributions"][0]
    assert sum(feature["baseline_counts"]) == first["n_baseline"]
    assert sum(feature["shifted_counts"]) == first["n_baseline"]
    assert len(feature["baseline_counts"]) == len(feature["shifted_counts"])
    assert feature["psi"] >= 0
    assert all(np.isfinite(row["probability"]) for row in first["shifted_scores"])


def test_label_shift_bootstraps_observed_holdout_rows_to_requested_prevalence():
    result = _run(shift_kind="label", positive_prevalence=0.75)
    assert result["feature_distributions"] == []
    assert result["requested_positive_prevalence"] == 0.75
    assert result["n_shifted"] == result["n_baseline"]
    assert result["shifted_positive_prevalence"] == 0.75
    assert sum(row["is_positive"] for row in result["shifted_scores"]) == round(0.75 * result["n_shifted"])


def test_reports_actual_rounded_split_fraction_for_non_divisible_sample_count():
    X, y = make_blobs_dataset(n_samples=41, noise=0.8, n_classes=2)
    result = held_out_shift_diagnostics(
        build_autopsy_classifier("logistic-regression"), X, y, ["Feature 1", "Feature 2"]
    )
    assert result["n_baseline"] == 11
    assert result["test_fraction"] == 11 / 41


@pytest.mark.parametrize("algorithm,params", [
    ("logistic-regression", {"C": 1.0}),
    ("gaussian-nb", {"var_smoothing": 1e-9}),
    ("decision-tree", {"max_depth": 5}),
    ("knn", {"n_neighbors": 5}),
    ("random-forest", {"n_estimators": 10}),
])
def test_existing_probability_classifier_factory_supports_shift_diagnostics(algorithm, params):
    X, y = make_blobs_dataset(n_samples=120, noise=0.8, n_classes=2)
    result = held_out_shift_diagnostics(
        build_autopsy_classifier(algorithm, params), X, y, ["Feature 1", "Feature 2"]
    )
    assert result["n_train"] + result["n_baseline"] == 120
    assert len(result["baseline_scores"]) == result["n_baseline"]


@pytest.mark.parametrize("overrides", [
    {"shift_kind": "unknown"},
    {"shift_feature_index": 2},
    {"shift_feature_index": True},
    {"shift_value": float("nan")},
    {"shift_value": 5.01},
    {"positive_prevalence": 0.05},
    {"random_state": -1},
])
def test_rejects_invalid_shift_controls(overrides):
    with pytest.raises(ValueError):
        _run(**overrides)


def test_rejects_non_finite_features_before_fitting():
    X, y = make_blobs_dataset(n_samples=80, noise=0.8, n_classes=2)
    X[0, 0] = np.inf
    with pytest.raises(ValueError, match="finite"):
        held_out_shift_diagnostics(
            build_autopsy_classifier("logistic-regression"), X, y, ["Feature 1", "Feature 2"]
        )


def test_feature_names_must_be_a_sequence_not_a_same_length_string():
    X, y = make_blobs_dataset(n_samples=80, noise=0.8, n_classes=2)
    with pytest.raises(ValueError, match="feature_names"):
        held_out_shift_diagnostics(build_autopsy_classifier("logistic-regression"), X, y, "XY")
