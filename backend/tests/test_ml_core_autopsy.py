import numpy as np
import pytest

from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import build_autopsy_classifier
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


def test_local_autopsy_factory_rejects_unimplemented_algorithms():
    with pytest.raises(ValueError, match="does not support algorithm"):
        build_autopsy_classifier("gp-classifier", {})
