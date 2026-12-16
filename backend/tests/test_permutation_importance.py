import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.datasets import make_blobs

from confluence_ml.algorithms.permutation import held_out_permutation_importance
from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.datasets.visualization import generate_builtin_dataset


def test_held_out_permutation_importance_is_seeded_and_uses_quarter_holdout():
    X, y = make_blobs(
        n_samples=160,
        centers=3,
        n_features=4,
        cluster_std=2.1,
        random_state=7,
    )
    kwargs = dict(
        estimator=LogisticRegression(max_iter=500, random_state=7),
        X=X,
        y=y,
        feature_names=["length", "width", "weight", "height"],
        scoring="balanced_accuracy",
        n_repeats=4,
        random_state=17,
    )

    first = held_out_permutation_importance(**kwargs)
    second = held_out_permutation_importance(**kwargs)

    assert first == second
    assert first["test_fraction"] == 0.25
    assert first["n_train"] == 120
    assert first["n_test"] == 40
    assert first["scoring"] == "balanced_accuracy"
    assert "not a confidence interval" in first["repeat_std_note"]
    assert len(first["features"]) == X.shape[1]
    for feature in first["features"]:
        assert len(feature["importance_repeats"]) == 4
        assert feature["importance_repeat_std"] == pytest.approx(
            np.std(feature["importance_repeats"])
        )


@pytest.mark.parametrize("dataset_name,n_samples,class_count", [("blobs-3class", 12, 3), ("blobs-4class", 16, 4)])
def test_held_out_permutation_importance_supports_seeded_multiclass_fixtures(dataset_name, n_samples, class_count):
    X, y = generate_builtin_dataset(dataset_name, n_samples=n_samples, noise=0.4)
    result = held_out_permutation_importance(
        build_autopsy_classifier("logistic-regression", {"C": 1}), X, y,
        ["Feature 1", "Feature 2"], scoring="f1_macro", n_repeats=2, random_state=42,
    )

    assert set(np.unique(y)) == set(range(class_count))
    assert result["n_train"] + result["n_test"] == n_samples
    assert result["n_test"] >= class_count
    assert result["scoring"] == "f1_macro"
    assert len(result["features"]) == 2


def test_held_out_permutation_importance_rejects_holdout_too_small_for_classes():
    X = np.arange(24, dtype=float).reshape(12, 2)
    y = np.repeat(np.arange(4), 3)
    with pytest.raises(ValueError, match="one held-out row per class"):
        held_out_permutation_importance(
            LogisticRegression(), X, y, ["a", "b"], n_repeats=2
        )


def test_held_out_permutation_importance_rejects_unbounded_or_invalid_inputs():
    X, y = make_blobs(n_samples=30, centers=2, random_state=3)
    with pytest.raises(ValueError, match="n_repeats"):
        held_out_permutation_importance(
            LogisticRegression(), X, y, ["x", "y"], n_repeats=11
        )
    with pytest.raises(ValueError, match="scoring must be"):
        held_out_permutation_importance(
            LogisticRegression(), X, y, ["x", "y"], scoring="roc_auc"
        )


def test_held_out_permutation_importance_caps_combined_work_before_fitting():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(1000, 32))
    y = np.tile([0, 1], 500)
    with pytest.raises(ValueError, match="computation limit"):
        held_out_permutation_importance(
            LogisticRegression(),
            X,
            y,
            [f"feature_{index}" for index in range(X.shape[1])],
            n_repeats=10,
        )


def test_permutation_importance_endpoint_returns_measured_holdout_results(client):
    response = client.post(
        "/api/explain/permutation-importance",
        json={
            "algorithm": "logistic-regression",
            "dataset_name": "blobs-3class",
            "hyperparameters": {"C": 1.0},
            "n_samples": 120,
            "noise": 0.5,
            "scoring": "f1_macro",
            "n_repeats": 3,
            "random_state": 19,
        },
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["scoring"] == "f1_macro"
    assert result["test_fraction"] == 0.25
    assert result["n_train"] == 90
    assert result["n_test"] == 30
    assert result["n_repeats"] == 3
    assert len(result["features"]) == 2
    assert all(len(feature["importance_repeats"]) == 3 for feature in result["features"])
    assert any("not a causal effect" in caveat for caveat in result["limitations"])


def test_permutation_importance_endpoint_rejects_unbounded_and_expensive_requests(client):
    base = {
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "n_samples": 1001,
    }
    response = client.post("/api/explain/permutation-importance", json=base)
    assert response.status_code == 422

    base["n_samples"] = 100
    base["algorithm"] = "gp-classifier"
    response = client.post("/api/explain/permutation-importance", json=base)
    assert response.status_code == 422
