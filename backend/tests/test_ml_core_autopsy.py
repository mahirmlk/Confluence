import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import AUTOPSY_CLASSIFIER_NAMES, build_autopsy_classifier
from confluence_ml.algorithms.training_errors import build_training_error_autopsy
from confluence_ml.algorithms.recommendations import recommend_algorithms
from confluence_ml.datasets.visualization import generate_builtin_dataset
from confluence_ml.datasets.synthetic import make_blobs_dataset
from app.algorithms.classification import CLASSIFICATION_ALGORITHMS
from app.algorithms.datasets import generate_dataset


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
def test_local_autopsy_factories_match_existing_server_estimators(algorithm, params):
    local = build_autopsy_classifier(algorithm, params)
    server = CLASSIFICATION_ALGORITHMS[algorithm](params)
    X_local, y_local = make_blobs_dataset(n_samples=120, noise=0.8)
    X_server, y_server = generate_dataset("blobs", n_samples=120, noise=0.8)

    np.testing.assert_array_equal(X_local, X_server)
    np.testing.assert_array_equal(y_local, y_server)
    local.fit(X_local, y_local)
    server.fit(X_server, y_server)
    np.testing.assert_array_equal(local.predict(X_local), server.predict(X_server))


def test_autopsy_is_a_server_independent_core_result_with_explicit_engine():
    X, y = make_blobs_dataset(n_samples=120, noise=0.8)
    model = build_autopsy_classifier("decision-tree", {"max_depth": 5})
    result = build_failure_autopsy(
        model,
        X,
        y,
        ["Feature 1", "Feature 2"],
        algorithm="decision-tree",
        hyperparameters={"max_depth": 5},
        dataset_name="blobs",
        noise=0.8,
        n_samples=len(X),
        test_fraction=0.25,
        random_state=42,
        max_cases=10,
        neighbor_count=3,
        engine="Pyodide Web Worker",
    )

    assert result["provenance"]["engine"] == "Pyodide Web Worker"
    assert result["split"]["train_size"] + result["split"]["test_size"] == len(X)
    assert result["metrics"]["total"] == result["split"]["test_size"]
    assert result["returned_failure_count"] == len(result["failures"])
    assert all(row["sample_id"] < len(X) for row in result["failures"])
    assert [case["sample_id"] for case in result["cases"]] == result["split"]["holdout_sample_ids"]
    assert all("features" not in case for case in result["cases"])
    assert all(case["probabilities"] is None or len(case["probabilities"]) == 2 for case in result["cases"])


def test_autopsy_case_ledger_keeps_native_probability_unavailable_as_null():
    X, y = make_blobs_dataset(n_samples=120, noise=0.8)
    result = build_failure_autopsy(
        LinearSVC(random_state=42), X, y, ["Feature 1", "Feature 2"],
        algorithm="linear-svm", hyperparameters={"C": 1.0},
        dataset_name="blobs", noise=0.8, n_samples=len(X),
        test_fraction=0.25, random_state=42, max_cases=10, neighbor_count=3,
        engine="Pyodide Web Worker",
    )

    assert [case["sample_id"] for case in result["cases"]] == result["split"]["holdout_sample_ids"]
    assert all(case["probabilities"] is None for case in result["cases"])


@pytest.mark.parametrize("dataset_name,n_samples,class_count", [("blobs-3class", 12, 3), ("blobs-4class", 16, 4)])
def test_synthetic_multiclass_autopsy_uses_stratified_holdout_and_class_metrics(dataset_name, n_samples, class_count):
    X, y = generate_builtin_dataset(dataset_name, n_samples=n_samples, noise=0.4)
    model = build_autopsy_classifier("decision-tree", {"max_depth": 5})
    result = build_failure_autopsy(
        model, X, y, ["Feature 1", "Feature 2"],
        algorithm="decision-tree", hyperparameters={"max_depth": 5},
        dataset_name=dataset_name, noise=0.4, n_samples=n_samples,
        test_fraction=0.25, random_state=42, max_cases=5, neighbor_count=2,
        engine="Pyodide Web Worker",
    )

    assert set(np.unique(y)) == set(range(class_count))
    assert result["split"]["strategy"] == "stratified random holdout"
    assert result["split"]["train_size"] + result["split"]["test_size"] == n_samples
    assert result["metrics"]["total"] == result["split"]["test_size"]
    assert len(result["metrics"]["per_class"]) == class_count
    assert len(result["metrics"]["confusion_matrix"]) == class_count


@pytest.mark.parametrize("dataset_name,n_samples", [("iris", 10), ("wine", 12), ("breast-cancer", 10)])
def test_registered_autopsy_sampling_preserves_each_class(dataset_name, n_samples):
    X, y = generate_builtin_dataset(dataset_name, n_samples=n_samples, noise=0.0, stratified=True)
    repeated_X, repeated_y = generate_builtin_dataset(dataset_name, n_samples=n_samples, noise=0.0, stratified=True)

    assert X.shape == (n_samples, 2)
    assert np.min(np.unique(y, return_counts=True)[1]) >= 2
    np.testing.assert_array_equal(X, repeated_X)
    np.testing.assert_array_equal(y, repeated_y)


def test_autopsy_fits_pipeline_preprocessing_only_on_training_rows():
    rng = np.random.default_rng(31)
    X = rng.normal(size=(120, 3)) * np.array([1.0, 100.0, 0.01])
    y = np.tile(np.array([0, 1]), 60)
    indices = np.arange(len(y))
    train_indices, _ = train_test_split(indices, test_size=0.25, random_state=42, stratify=y)
    estimator = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", build_autopsy_classifier("logistic-regression", {"C": 1.0})),
    ])

    result = build_failure_autopsy(
        estimator, X, y, ["small", "large", "tiny"],
        algorithm="logistic-regression", hyperparameters={"C": 1.0},
        dataset_name="uploaded-csv", noise=0.0, n_samples=len(X),
        test_fraction=0.25, random_state=42, max_cases=10, neighbor_count=3,
        engine="Pyodide Web Worker",
    )

    np.testing.assert_allclose(estimator.named_steps["scale"].mean_, X[train_indices].mean(axis=0))
    assert result["split"]["train_size"] == len(train_indices)
    assert result["metrics"]["total"] == len(y) - len(train_indices)
    assert all([feature["name"] for feature in failure["features"]] == ["small", "large", "tiny"] for failure in result["failures"])


def test_local_autopsy_factory_rejects_unimplemented_algorithms():
    for algorithm in ("gp-classifier", "mlp"):
        with pytest.raises(ValueError, match="does not support algorithm"):
            build_autopsy_classifier(algorithm, {})


def test_local_autopsy_factory_matches_the_existing_api_allowlist():
    expected = set(CLASSIFICATION_ALGORITHMS) - {"gp-classifier", "mlp"}
    assert set(AUTOPSY_CLASSIFIER_NAMES) == expected
    for algorithm in expected:
        assert build_autopsy_classifier(algorithm, {}) is not None


def test_training_error_autopsy_reports_resubstitution_predictions_and_legacy_shape():
    X, y = generate_builtin_dataset("moons", n_samples=240, noise=0.8)
    params = {"max_depth": 2}
    result = build_training_error_autopsy("decision-tree", X, y, ["x", "y"], params)
    model = build_autopsy_classifier("decision-tree", params).fit(X, y)
    predicted = model.predict(X).astype(int)

    assert result["total_samples"] == len(y)
    assert result["total_wrong"] == int(np.count_nonzero(predicted != y))
    assert result["error_rate"] == round(float(np.mean(predicted != y)), 4)
    assert all(0 <= case["index"] < len(y) for case in result["analyses"])
    assert all(case["nearest_correct"] for case in result["analyses"])
    assert all(case["decision_path"] for case in result["analyses"])


def test_training_error_autopsy_can_preserve_legacy_estimator_registry():
    X, y = make_blobs_dataset(n_samples=80, noise=0.8)
    params = {"n_neighbors": 5}
    result = build_training_error_autopsy(
        "knn", X, y, params=params,
        estimator_factory=lambda name, values: CLASSIFICATION_ALGORITHMS[name](values),
    )
    model = CLASSIFICATION_ALGORITHMS["knn"](params).fit(X, y)
    assert result["total_wrong"] == int(np.count_nonzero(model.predict(X) != y))
    assert result["total_samples"] == 80


def test_training_error_autopsy_rejects_invalid_inputs_before_fit():
    X, y = make_blobs_dataset(n_samples=40, noise=0.8)
    with pytest.raises(ValueError, match="finite non-empty feature matrix"):
        build_training_error_autopsy("knn", np.full_like(X, np.nan), y)
    with pytest.raises(ValueError, match="at least two integer classes"):
        build_training_error_autopsy("knn", X, np.zeros(len(y)))


def test_algorithm_recommendations_are_deterministic_qualitative_rules():
    recommendations = recommend_algorithms("blobs-3class", 300, 2, [100, 100, 100])
    assert [item["name"] for item in recommendations] == ["knn", "gaussian-nb", "gradient-boosting"]
    assert all(item["confidence"] is None for item in recommendations)
    assert all(item["reason"] for item in recommendations)
    assert recommend_algorithms("iris", 150, 4, [50, 50, 50])[0]["name"] == "knn"


def test_algorithm_recommendations_reject_misaligned_measured_counts():
    with pytest.raises(ValueError, match="sum to the observed sample count"):
        recommend_algorithms("blobs", 100, 2, [40, 40])


def test_algorithm_recommendations_count_observed_classes_not_label_gaps():
    recommendations = recommend_algorithms("unknown-fixture", 1000, 2, [500, 0, 500])
    assert "gradient-boosting" not in [item["name"] for item in recommendations]
