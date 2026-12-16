import numpy as np
import pytest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.fairness import held_out_group_diagnostics
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.datasets.visualization import generate_builtin_dataset


def test_group_diagnostics_use_seeded_stratified_holdout_and_return_raw_scores():
    X, y = make_blobs_dataset(n_samples=160, noise=1.5, n_classes=2)
    kwargs = dict(
        estimator=build_autopsy_classifier("logistic-regression", {"C": 1}),
        X=X,
        y=y,
        feature_names=["Feature 1", "Feature 2"],
        group_feature_index=0,
        group_quantile=0.5,
        random_state=42,
    )
    result = held_out_group_diagnostics(**kwargs)
    assert result == held_out_group_diagnostics(**kwargs)
    assert result["n_train"] == 120
    assert result["n_test"] == 40
    assert result["group_feature"] == "Feature 1"
    assert result["group_quantile"] == 0.5
    assert len(result["holdout_scores"]) == result["n_test"]
    assert {row["group_code"] for row in result["holdout_scores"]} == {0, 1}
    assert all(0 <= row["probability"] <= 1 for row in result["holdout_scores"])
    assert sum(result["group_train_counts"]) == result["n_train"]
    train_indices, _ = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=42, stratify=y
    )
    assert result["group_cutoff"] == pytest.approx(np.quantile(X[train_indices, 0], 0.5))
    assert "not sensitive" in result["limitations"][0]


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
def test_group_diagnostics_reuse_existing_probability_classifiers(algorithm, params):
    X, y = make_blobs_dataset(n_samples=120, noise=1.5, n_classes=2)
    result = held_out_group_diagnostics(
        build_autopsy_classifier(algorithm, params), X, y,
        ["Feature 1", "Feature 2"], group_feature_index=1,
    )
    assert result["n_train"] + result["n_test"] == len(y)
    assert len(result["holdout_scores"]) == result["n_test"]
    assert {row["group_code"] for row in result["holdout_scores"]} == {0, 1}


@pytest.mark.parametrize(
    "dataset_name",
    ["moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard"],
)
def test_group_diagnostics_accept_other_seeded_binary_fixtures(dataset_name):
    X, y = generate_builtin_dataset(dataset_name, n_samples=120, noise=0.3)
    result = held_out_group_diagnostics(
        build_autopsy_classifier("logistic-regression", {"C": 1}), X, y,
        ["Feature 1", "Feature 2"], group_feature_index=0, group_quantile=0.5,
    )
    assert result["n_train"] + result["n_test"] == 120
    assert {row["group_code"] for row in result["holdout_scores"]} == {0, 1}
    assert "not sensitive" in result["limitations"][0]


def test_group_diagnostics_reject_invalid_cutoff_and_nonfinite_features():
    X, y = make_blobs_dataset(n_samples=120, noise=1.5, n_classes=2)
    with pytest.raises(ValueError, match="group_quantile"):
        held_out_group_diagnostics(
            build_autopsy_classifier("logistic-regression"), X, y,
            ["Feature 1", "Feature 2"], group_quantile=0.1,
        )
    X[0, 0] = np.nan
    with pytest.raises(ValueError, match="finite"):
        held_out_group_diagnostics(
            build_autopsy_classifier("logistic-regression"), X, y,
            ["Feature 1", "Feature 2"],
        )


def test_group_diagnostics_accepts_train_only_pipeline_and_general_dataset_wording():
    X, y = generate_builtin_dataset("moons", n_samples=160, noise=0.2)
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", build_autopsy_classifier("logistic-regression", {"C": 1})),
    ])
    result = held_out_group_diagnostics(
        estimator, X, y, ["Length", "Width"], group_feature_index=1,
        group_quantile=0.5, random_state=42,
    )

    assert result["n_train"] == 120
    assert result["n_test"] == 40
    assert result["group_feature"] == "Width"
    assert sum(result["group_train_counts"]) == result["n_train"]
    assert sum(score["group_code"] in (0, 1) for score in result["holdout_scores"]) == 40
    assert any("selected dataset" in item for item in result["limitations"])
