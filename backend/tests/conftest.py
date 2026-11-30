import pytest
from fastapi.testclient import TestClient

import app.main as main
from app.main import app


@pytest.fixture(autouse=True)
def _reset_rate_limit_store():
    """Keep the shared per-IP fixed window from leaking across tests."""
    main._rate_limit_store.clear()
    yield
    main._rate_limit_store.clear()


@pytest.fixture
def client():
    return TestClient(app, raise_server_exceptions=False)


@pytest.fixture
def sample_classification_request():
    return {
        "algorithm": "logistic-regression",
        "dataset_name": "blobs",
        "hyperparameters": {"C": 1.0},
        "resolution": 20,
        "noise": 0.5,
        "n_samples": 50,
    }
