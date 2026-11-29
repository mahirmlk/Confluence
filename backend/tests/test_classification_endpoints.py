import json

import pytest


def test_cross_validation(client):
    response = client.post("/api/classification/cross-validation", json={
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "hyperparameters": {"C": 1.0},
        "n_folds": 3,
        "noise": 0.5,
        "n_samples": 50,
    })
    assert response.status_code == 200
    data = response.json()
    assert "folds" in data
    assert "mean_accuracy" in data
    assert "std_accuracy" in data
    assert len(data["folds"]) == 3
    assert all("accuracy" in f and "grid" in f for f in data["folds"])


def test_coefficients_endpoint(client):
    response = client.post("/api/classification/coefficients", json={
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "hyperparameters": {"C": 1.0},
        "noise": 0.5,
        "n_samples": 50,
    })
    assert response.status_code == 200
    data = response.json()
    assert "coefficients" in data
    assert "model_type" in data


def test_learning_curve_endpoint(client):
    response = client.post("/api/classification/learning-curve", json={
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "hyperparameters": {"C": 1.0},
        "noise": 0.5,
        "n_samples": 80,
    })
    assert response.status_code == 200
    data = response.json()
    assert "train_sizes" in data
    assert "train_scores" in data
    assert "validation_scores" in data


def test_sensitivity_endpoint(client):
    response = client.post("/api/classification/sensitivity", json={
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "hyperparameters": {},
        "param1": "C",
        "param1_range": [0.1, 1.0, 10.0],
        "param2": "C",
        "param2_range": [0.1, 1.0, 10.0],
        "noise": 0.5,
        "n_samples": 50,
    })
    assert response.status_code == 200
    data = response.json()
    assert "param1_values" in data
    assert "param2_values" in data
    assert "accuracy_grid" in data


def test_sensitivity_endpoint_serializes_invalid_grid_cell_as_unavailable(client):
    response = client.post("/api/classification/sensitivity", json={
        "algorithm": "knn",
        "dataset_name": "blobs",
        "hyperparameters": {},
        "param1": "n_neighbors",
        "param1_range": [200],
        "param2": "n_neighbors",
        "param2_range": [200],
        "noise": 0.5,
        "n_samples": 50,
    })

    assert response.status_code == 200
    data = response.json()
    assert data["accuracy_grid"] == [[None]]
    assert data["error_grid"][0][0].startswith("ValueError:")


@pytest.mark.parametrize("range_field", ["param1_range", "param2_range"])
def test_sensitivity_rejects_empty_parameter_range(client, range_field):
    payload = {
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "hyperparameters": {},
        "param1": "C",
        "param1_range": [1.0],
        "param2": "C",
        "param2_range": [1.0],
        "noise": 0.5,
        "n_samples": 50,
    }
    payload[range_field] = []

    response = client.post("/api/classification/sensitivity", json=payload)

    assert response.status_code == 422


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("range_field", ["param1_range", "param2_range"])
def test_sensitivity_rejects_non_finite_parameter_values(client, range_field, value):
    payload = {
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "hyperparameters": {},
        "param1": "C",
        "param1_range": [1.0],
        "param2": "C",
        "param2_range": [1.0],
        "noise": 0.5,
        "n_samples": 50,
    }
    payload[range_field] = [value]

    response = client.post(
        "/api/classification/sensitivity",
        content=json.dumps(payload, allow_nan=True),
        headers={"content-type": "application/json"},
    )

    assert response.status_code == 422


def test_decision_path_endpoint(client):
    response = client.post("/api/classification/decision-path", json={
        "algorithm": "decision-tree",
        "dataset_name": "blobs",
        "hyperparameters": {"max_depth": 5},
        "point": [0.0, 0.0],
        "noise": 0.5,
        "n_samples": 50,
    })
    assert response.status_code == 200
    data = response.json()
    assert "path" in data
    assert "prediction" in data
    assert "model_type" in data
