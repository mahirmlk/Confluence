import numpy as np
import pytest
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import AUTOPSY_CLASSIFIER_NAMES, build_autopsy_classifier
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
