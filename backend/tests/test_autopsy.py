import numpy as np
import pytest
from sklearn.datasets import make_moons
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from app.algorithms.autopsy import (
    _class_probabilities,
    _decision_path,
    _effective_hyperparameters,
    _hypotheses,
    _proposed_test,
    build_failure_autopsy,
)


def _moons_fixture(n_samples=180, noise=0.5):
    return make_moons(n_samples=n_samples, noise=noise, random_state=7)


def _run_knn_autopsy(X, y, **overrides):
    options = dict(
        algorithm="knn",
        hyperparameters={"n_neighbors": 1},
        dataset_name="fixture-moons",
        noise=0.5,
        n_samples=len(X),
        test_fraction=0.25,
        random_state=13,
        max_cases=10,
        neighbor_count=3,
    )
    options.update(overrides)
    return build_failure_autopsy(
        KNeighborsClassifier(n_neighbors=options["hyperparameters"]["n_neighbors"]),
        X,
        y,
        ["x1", "x2"],
        **options,
    )


def test_autopsy_uses_a_stratified_holdout_and_matches_independent_metrics():
    X, y = _moons_fixture()
    result = _run_knn_autopsy(X, y)

    train_indices, test_indices = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=13, stratify=y
    )
    model = KNeighborsClassifier(n_neighbors=1).fit(X[train_indices], y[train_indices])
    predictions = model.predict(X[test_indices])

    assert result["split"]["train_size"] == len(train_indices) == 135
    assert result["split"]["test_size"] == len(test_indices) == 45
    assert result["split"]["train_sample_ids"] == train_indices.tolist()
    assert result["split"]["holdout_sample_ids"] == test_indices.tolist()
    assert set(result["split"]["train_sample_ids"]).isdisjoint(result["split"]["holdout_sample_ids"])
    assert sorted(result["split"]["train_sample_ids"] + result["split"]["holdout_sample_ids"]) == list(range(len(y)))
    assert result["metrics"]["total"] == len(test_indices)
    assert result["metrics"]["accuracy"] == pytest.approx(
        accuracy_score(y[test_indices], predictions)
    )
    assert result["metrics"]["errors"] == int(np.sum(predictions != y[test_indices]))
    assert result["failure_count"] == result["metrics"]["errors"]
    assert result["failure_count"] > 0
    assert [case["sample_id"] for case in result["cases"]] == test_indices.tolist()
    assert all(set(case) == {"sample_id", "expected_class", "predicted_class", "probabilities"} for case in result["cases"])
    assert sum(case["expected_class"] == case["predicted_class"] for case in result["cases"]) == round(result["metrics"]["accuracy"] * len(test_indices))
    assert all(case["probabilities"] is None or abs(sum(row["probability"] for row in case["probabilities"]) - 1) <= 5e-6 for case in result["cases"])

    train_ids = set(int(index) for index in train_indices)
    test_ids = set(int(index) for index in test_indices)
    for failure in result["failures"]:
        assert failure["sample_id"] in test_ids
        assert failure["sample_id"] not in train_ids
        assert failure["expected_class"] != failure["predicted_class"]


def test_autopsy_is_deterministic_for_the_same_split_and_estimator():
    X, y = _moons_fixture()
    first = _run_knn_autopsy(X, y)
    second = _run_knn_autopsy(X, y)

    first["provenance"].pop("computed_at")
    second["provenance"].pop("computed_at")
    assert first == second


def test_neighbors_are_training_rows_only_and_values_match_the_source_data():
    X, y = _moons_fixture()
    result = _run_knn_autopsy(X, y, neighbor_count=4)
    train_indices, _ = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=13, stratify=y
    )
    train_ids = set(int(index) for index in train_indices)

    assert result["failures"]
    for failure in result["failures"]:
        assert 1 <= len(failure["neighbors"]) <= 4
        distances = [neighbor["distance"] for neighbor in failure["neighbors"]]
        assert distances == sorted(distances)
        for neighbor in failure["neighbors"]:
            sample_id = neighbor["sample_id"]
            assert sample_id in train_ids
            assert neighbor["label"] == int(y[sample_id])
            assert neighbor["features"][0]["value"] == pytest.approx(
                float(X[sample_id, 0]), abs=1e-6
            )
            assert neighbor["features"][1]["value"] == pytest.approx(
                float(X[sample_id, 1]), abs=1e-6
            )
    assert "standardized" in result["failures"][0]["neighbor_distance_space"]


def test_autopsy_separates_observations_hypotheses_and_proposed_tests():
    X, y = _moons_fixture()
    result = _run_knn_autopsy(X, y, max_cases=3)

    assert result["failures"]
    for failure in result["failures"]:
        assert failure["observations"]
        assert failure["hypotheses"]
        assert all(
            hypothesis["status"] == "possible explanation"
            for hypothesis in failure["hypotheses"]
        )
        assert failure["evidence"]
        if failure["proposed_test"] is None:
            assert failure["proposed_test_unavailable_reason"]
        else:
            proposed = failure["proposed_test"]
            assert proposed["parameter"] == "n_neighbors"
            assert proposed["candidate_hyperparameters"]["n_neighbors"] == (
                proposed["candidate_value"]
            )
            assert 1 <= proposed["candidate_value"] <= 30
            assert proposed["candidate_value"] != proposed["baseline_value"]
            assert proposed["limitations"]


def test_proposed_tests_are_bounded_and_respect_algorithm_families():
    proposed, reason = _proposed_test(
        "knn", {"n_neighbors": 5}, extrapolated=False
    )
    assert reason is None
    assert proposed is not None
    assert proposed["baseline_value"] == 5
    assert proposed["candidate_value"] == 7
    assert proposed["candidate_hyperparameters"] == {"n_neighbors": 7}

    proposed, _ = _proposed_test(
        "decision-tree", {"max_depth": 5}, extrapolated=False, prefer_lower=True
    )
    assert proposed is not None
    assert proposed["candidate_value"] == 3

    proposed, _ = _proposed_test(
        "random-forest", {"n_estimators": 100}, extrapolated=False
    )
    assert proposed is not None
    assert proposed["candidate_value"] == 150

    proposed, _ = _proposed_test(
        "logistic-regression", {"C": 1.0}, extrapolated=False
    )
    assert proposed is not None
    assert proposed["candidate_value"] == 10.0

    proposed, _ = _proposed_test(
        "gaussian-nb", {"var_smoothing": 1e-9}, extrapolated=False
    )
    assert proposed is not None
    assert proposed["candidate_value"] == 1e-8

    proposed, reason = _proposed_test(
        "knn", {"n_neighbors": 5}, extrapolated=True
    )
    assert proposed is None
    assert "outside the training range" in reason

    proposed, reason = _proposed_test("perceptron", {}, extrapolated=False)
    assert proposed is None
    assert "No bounded single-parameter" in reason


def test_decision_path_reports_the_estimator_class_label_not_the_leaf_index():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1, 1, 2, 2])
    model = DecisionTreeClassifier(max_depth=1, random_state=42).fit(X, y)

    assert _decision_path(model, np.array([0.0]), ["x"])[-1].endswith("Class 1")
    assert _decision_path(model, np.array([3.0]), ["x"])[-1].endswith("Class 2")


def test_effective_tree_depth_reports_the_configured_limit_not_realized_depth():
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1, 1, 2, 2])
    model = DecisionTreeClassifier(max_depth=8, random_state=42).fit(X, y)

    assert model.get_depth() == 1
    assert _effective_hyperparameters(
        "decision-tree", model, {"max_depth": 8}
    ) == {"max_depth": 8}


def test_predicted_score_uses_estimator_prediction_when_probability_order_disagrees():
    class ProbabilityEstimator:
        classes_ = np.array([1, 2])

        def predict_proba(self, _point):
            return np.array([[0.8, 0.2]])

    rows, predicted_score = _class_probabilities(
        ProbabilityEstimator(), np.array([0.0]), np.array([1, 2]), predicted_class=2
    )

    assert rows == [
        {"class_label": 1, "probability": 0.8},
        {"class_label": 2, "probability": 0.2},
    ]
    assert predicted_score == 0.2


def test_signed_negative_score_gap_is_not_misreported_as_a_close_margin():
    common = dict(
        sample_id=3,
        expected_class=1,
        predicted_class=2,
        predicted_probability=0.2,
        true_class_probability=0.8,
        neighbors=[],
        decision_path=[],
        outside_features=[],
    )

    close = _hypotheses(**common, margin=-0.1)
    wide = _hypotheses(**common, margin=-0.6)

    assert any("close model scores" in item["statement"] for item in close)
    assert not any("close model scores" in item["statement"] for item in wide)


@pytest.mark.parametrize(
    "mutator, message",
    [
        (lambda X, y: (X[:-1], y), "one target for each row"),
        (lambda X, y: (np.where(np.arange(len(X))[:, None] == 0, np.nan, X), y), "finite numeric"),
        (lambda X, y: (X, y.astype(float)), "integer class labels"),
        (lambda X, y: (X, np.zeros(len(y), dtype=int)), "at least two classes"),
        (lambda X, y: (X, np.where(np.arange(len(y)) == 0, 1, 0)), "at least two samples"),
    ],
)
def test_autopsy_rejects_invalid_data_before_fitting(mutator, message):
    X, y = _moons_fixture(n_samples=40)
    bad_X, bad_y = mutator(X, y)
    with pytest.raises(ValueError, match=message):
        _run_knn_autopsy(bad_X, bad_y)


def test_autopsy_rejects_unbounded_or_misaligned_requests():
    X, y = _moons_fixture(n_samples=60)
    with pytest.raises(ValueError, match="test_fraction"):
        _run_knn_autopsy(X, y, test_fraction=0.05)
    with pytest.raises(ValueError, match="max_cases"):
        _run_knn_autopsy(X, y, max_cases=0)
    with pytest.raises(ValueError, match="neighbor_count"):
        _run_knn_autopsy(X, y, neighbor_count=11)
    with pytest.raises(ValueError, match="feature_names"):
        build_failure_autopsy(
            KNeighborsClassifier(),
            X,
            y,
            ["only-one"],
            algorithm="knn",
            hyperparameters={"n_neighbors": 5},
            dataset_name="fixture",
            noise=0.5,
            n_samples=len(X),
        )

    too_many_samples = np.random.default_rng(3).normal(size=(1001, 2))
    with pytest.raises(ValueError, match="1000 samples"):
        _run_knn_autopsy(too_many_samples, np.tile([0, 1], 501)[:1001])

    too_many_features = np.random.default_rng(3).normal(size=(60, 33))
    with pytest.raises(ValueError, match="32 features"):
        build_failure_autopsy(
            KNeighborsClassifier(),
            too_many_features,
            np.tile([0, 1], 30),
            [f"f{index}" for index in range(33)],
            algorithm="knn",
            hyperparameters={"n_neighbors": 5},
            dataset_name="fixture",
            noise=0.5,
            n_samples=60,
        )


def test_autopsy_endpoint_returns_measured_holdout_evidence(client):
    response = client.post(
        "/api/evaluation/autopsy",
        json={
            "algorithm": "knn",
            "dataset_name": "moons",
            "hyperparameters": {"n_neighbors": 1},
            "n_samples": 160,
            "noise": 0.5,
            "test_fraction": 0.25,
            "random_state": 42,
            "max_cases": 5,
            "neighbor_count": 3,
        },
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["schema_version"] == 1
    assert result["provenance"]["engine"] == "FastAPI server computation"
    assert result["config"]["algorithm"] == "knn"
    assert result["config"]["effective_hyperparameters"]["n_neighbors"] == 1
    assert result["config"]["n_samples"] == 160
    assert result["split"]["train_size"] + result["split"]["test_size"] == 160
    assert len(result["split"]["holdout_sample_ids"]) == result["split"]["test_size"]
    assert set(result["split"]["holdout_sample_ids"]).isdisjoint(result["split"]["train_sample_ids"])
    assert result["metrics"]["total"] == result["split"]["test_size"]
    assert result["failure_count"] >= 1
    assert len(result["failures"]) == min(5, result["failure_count"])
    assert result["returned_failure_count"] == len(result["failures"])
    assert result["truncated"] == (result["failure_count"] > len(result["failures"]))
    assert len(result["feature_names"]) == 2
    assert any("causal" in limitation for limitation in result["limitations"])

    for failure in result["failures"]:
        assert failure["expected_class"] != failure["predicted_class"]
        assert failure["observations"]
        assert failure["evidence"]
        assert all(
            hypothesis["status"] == "possible explanation"
            for hypothesis in failure["hypotheses"]
        )
        if failure["proposed_test"] is None:
            assert failure["proposed_test_unavailable_reason"]
        else:
            assert failure["proposed_test"]["candidate_hyperparameters"]


def test_autopsy_endpoint_reports_actual_sample_count_for_bounded_datasets(client):
    response = client.post(
        "/api/evaluation/autopsy",
        json={
            "algorithm": "logistic-regression",
            "dataset_name": "iris",
            "hyperparameters": {"C": 1.0},
            "n_samples": 300,
            "test_fraction": 0.25,
            "random_state": 7,
        },
    )

    assert response.status_code == 200, response.text
    result = response.json()
    assert result["config"]["requested_n_samples"] == 300
    assert result["config"]["n_samples"] == 150
    assert result["feature_names"] == ["petal_length", "petal_width"]
    assert result["split"]["train_size"] + result["split"]["test_size"] == 150


def test_autopsy_endpoint_rejects_unsupported_algorithms_and_bounds(client):
    base = {
        "algorithm": "knn",
        "dataset_name": "moons",
        "n_samples": 120,
    }
    response = client.post(
        "/api/evaluation/autopsy", json={**base, "algorithm": "mlp"}
    )
    assert response.status_code == 422
    assert "unavailable" in response.json()["error"]

    response = client.post(
        "/api/evaluation/autopsy", json={**base, "n_samples": 1001}
    )
    assert response.status_code == 422

    response = client.post(
        "/api/evaluation/autopsy", json={**base, "test_fraction": 0.6}
    )
    assert response.status_code == 422

    response = client.post(
        "/api/evaluation/autopsy", json={**base, "dataset_name": "not-a-dataset"}
    )
    assert response.status_code == 422
    assert "Unknown dataset" in response.json()["error"]

    response = client.post(
        "/api/evaluation/autopsy",
        json={**base, "dataset_name": "digits-full", "n_samples": 120},
    )
    assert response.status_code == 422
    assert "32 features" in response.json()["error"]
