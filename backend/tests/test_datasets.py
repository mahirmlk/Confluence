import numpy as np
from app.algorithms.datasets import generate_dataset, DATASET_GENERATORS


def test_generate_dataset_returns_numpy_arrays():
    X, y = generate_dataset("blobs", n_samples=100, noise=0.5)
    assert isinstance(X, np.ndarray)
    assert isinstance(y, np.ndarray)
    assert X.shape == (100, 2)
    assert y.shape == (100,)


def test_all_datasets_produce_valid_output():
    for name in DATASET_GENERATORS:
        X, y = generate_dataset(name, n_samples=50, noise=0.3)
        assert X.ndim == 2
        assert y.ndim == 1
        assert len(X) == len(y)


def test_unknown_dataset_raises():
    import pytest
    with pytest.raises(ValueError, match="Unknown dataset"):
        generate_dataset("nonexistent-dataset")


def test_dataset_catalog_marks_legacy_license_labels_unverified(client):
    response = client.get("/api/datasets/v2/datasets")

    assert response.status_code == 200
    datasets = response.json()["datasets"]
    assert datasets
    assert all(dataset["provenance_status"] == "unverified" for dataset in datasets)

    titanic = next(dataset for dataset in datasets if dataset["name"] == "titanic")
    assert titanic["license"] == "DbCL-1.0"
    assert titanic["license_url"] is None
    assert titanic["source_url"] is None
    assert titanic["derived_sha256"] is None


def test_dataset_detail_exposes_provenance_evidence_fields(client):
    response = client.get("/api/datasets/v2/datasets/iris")

    assert response.status_code == 200
    metadata = response.json()["metadata"]
    assert metadata["provenance_status"] == "unverified"
    assert metadata["source_url"] is None
    assert metadata["license_url"] is None
    assert metadata["preprocessing_notes"] is None
