import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from confluence_ml.algorithms.calibration import held_out_calibration_diagnostics
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.datasets.visualization import generate_builtin_dataset


def test_calibration_diagnostics_are_deterministic_raw_scores_on_stratified_holdout():
    X, y = make_blobs_dataset(n_samples=160, noise=1.8, n_classes=2)

    def compute():
        return held_out_calibration_diagnostics(
            LogisticRegression(max_iter=500, random_state=42),
            X,
            y,
            n_bins=8,
            random_state=42,
        )

    result = compute()
    assert result == compute()
    assert result["n_train"] == 120
    assert result["n_test"] == 40
    assert result["test_fraction"] == 0.25
    assert result["positive_class"] == 1
    assert result["n_bins"] == 8
    assert result["score_semantics"] == "raw_model_probabilities_uncalibrated"
    assert result["calibrator_fitted"] is False
    assert sum(bin_["count"] for bin_ in result["bins"]) == result["n_test"]
    assert len(result["holdout_scores"]) == result["n_test"]
    assert all(0 <= row["probability"] <= 1 for row in result["holdout_scores"])
    assert all(isinstance(row["is_positive"], bool) for row in result["holdout_scores"])
    assert all(
        bin_["mean_confidence"] is None and bin_["observed_positive_rate"] is None
        for bin_ in result["bins"] if bin_["count"] == 0
    )
    assert 0 <= result["brier_score"] <= 1
    assert result["log_loss"] >= 0
    assert np.isfinite([result["brier_score"], result["log_loss"]]).all()


def test_calibration_diagnostics_reject_multiclass_and_invalid_bins():
    X, y = make_blobs_dataset(n_samples=120, noise=1.0, n_classes=3)
    with pytest.raises(ValueError, match="exactly two classes"):
        held_out_calibration_diagnostics(LogisticRegression(), X, y)

    X, y = make_blobs_dataset(n_samples=120, noise=1.0, n_classes=2)
    with pytest.raises(ValueError, match="n_bins"):
        held_out_calibration_diagnostics(LogisticRegression(), X, y, n_bins=21)


@pytest.mark.parametrize(
    "algorithm,params",
    [
        ("logistic-regression", {"C": 1.0}),
        ("gaussian-nb", {"var_smoothing": 1e-9}),
        ("decision-tree", {"max_depth": 5}),
        ("knn", {"n_neighbors": 5}),
        ("random-forest", {"n_estimators": 20}),
    ],
)
def test_calibration_diagnostics_support_existing_probability_classifiers(algorithm, params):
    X, y = make_blobs_dataset(n_samples=120, noise=0.7, n_classes=2)
    result = held_out_calibration_diagnostics(
        build_autopsy_classifier(algorithm, params), X, y, n_bins=10
    )
    assert result["n_train"] + result["n_test"] == len(y)
    assert len(result["holdout_scores"]) == result["n_test"]
    assert np.isfinite(result["brier_score"])
    assert np.isfinite(result["log_loss"])
    assert sum(bin_["count"] for bin_ in result["bins"]) == result["n_test"]


@pytest.mark.parametrize(
    "dataset_name",
    ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"],
)
def test_calibration_diagnostics_accept_other_seeded_binary_fixtures(dataset_name):
    X, y = generate_builtin_dataset(dataset_name, n_samples=120, noise=0.3)
    result = held_out_calibration_diagnostics(
        LogisticRegression(max_iter=500, random_state=42), X, y, n_bins=10, random_state=42
    )
    assert result["positive_class"] == 1
    assert result["n_train"] + result["n_test"] == 120
    assert len(result["holdout_scores"]) == result["n_test"]
    assert sum(bin_["count"] for bin_ in result["bins"]) == result["n_test"]
    assert np.isfinite([result["brier_score"], result["log_loss"]]).all()


def test_calibration_diagnostics_accept_train_only_preprocessing_pipeline():
    X, y = generate_builtin_dataset("moons", n_samples=160, noise=0.25)
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", build_autopsy_classifier("logistic-regression", {"C": 1})),
    ])
    result = held_out_calibration_diagnostics(estimator, X, y, n_bins=8, random_state=42)

    assert result["n_train"] == 120
    assert result["n_test"] == 40
    assert result["calibrator_fitted"] is False
    assert sum(bin_["count"] for bin_ in result["bins"]) == 40
    assert np.isfinite([result["brier_score"], result["log_loss"]]).all()
