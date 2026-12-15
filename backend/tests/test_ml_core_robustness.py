"""Numerical and input-contract checks for held-out shift diagnostics."""

import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.robustness import held_out_shift_diagnostics
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.datasets.visualization import generate_builtin_dataset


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


def test_drift_metrics_exact_for_pure_translation():
    # Covariate shift adds a constant to one feature: Wasserstein-1 for
    # that feature is exactly |shift| (empirical translation identity),
    # untouched features have both distances exactly 0.
    result = _run(shift_value=0.5)
    shifted_feature = result["feature_distributions"][0]
    other_feature = result["feature_distributions"][1]
    assert shifted_feature["wasserstein1"] == pytest.approx(0.5, abs=1e-9)
    assert 0.0 < shifted_feature["ks_statistic"] <= 1.0
    assert other_feature["wasserstein1"] == 0.0
    assert other_feature["ks_statistic"] == 0.0
    assert other_feature["psi"] == pytest.approx(0.0, abs=1e-9)
    # Unit-free form is positive and finite for the shifted feature.
    assert shifted_feature["wasserstein1_over_training_std"] > 0


def test_drift_metrics_zero_shift_is_identical_distributions():
    result = _run(shift_value=0.0)
    for feature in result["feature_distributions"]:
        assert feature["ks_statistic"] == 0.0
        assert feature["wasserstein1"] == 0.0
        assert feature["wasserstein1_over_training_std"] == 0.0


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


def test_standardized_covariate_shift_uses_only_training_feature_scale():
    X, y = make_blobs_dataset(n_samples=160, noise=0.8, n_classes=2)
    train_indices, _ = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=y)
    result = held_out_shift_diagnostics(
        build_autopsy_classifier("logistic-regression"), X, y, ["Feature 1", "Feature 2"],
        shift_kind="covariate", shift_feature_index=0, shift_value=1.25,
        standardized_shift=True, row_ids=[f"{index}" for index in range(len(y))], random_state=42,
    )
    expected_scale = float(np.std(X[train_indices, 0]))
    assert result["shift_scale"] == expected_scale
    assert result["applied_shift"] == 1.25 * expected_scale
    assert result["shift_value"] == 1.25
    assert len(result["baseline_scores"]) == len(result["shifted_scores"])
    assert result["baseline_row_ids"] == result["shifted_row_ids"]
    assert len(result["baseline_row_ids"]) == result["n_baseline"]
    raw_unit_result = held_out_shift_diagnostics(
        build_autopsy_classifier("logistic-regression"), X, y, ["Feature 1", "Feature 2"],
        shift_kind="covariate", shift_feature_index=0, shift_value=result["applied_shift"],
        row_ids=[f"{index}" for index in range(len(y))], random_state=42,
    )
    assert result["shifted_scores"] == raw_unit_result["shifted_scores"]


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


@pytest.mark.parametrize(
    "dataset_name",
    ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"],
)
def test_shift_diagnostics_accept_other_seeded_binary_fixtures(dataset_name):
    X, y = generate_builtin_dataset(dataset_name, n_samples=120, noise=0.3)
    result = held_out_shift_diagnostics(
        build_autopsy_classifier("logistic-regression", {"C": 1}),
        X, y, ["Feature 1", "Feature 2"], shift_kind="covariate",
        shift_feature_index=0, shift_value=0.25, random_state=42,
    )
    assert result["n_train"] + result["n_baseline"] == 120
    assert len(result["baseline_scores"]) == len(result["shifted_scores"])
    assert len(result["feature_distributions"]) == 2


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
