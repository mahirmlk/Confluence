import numpy as np
import pytest
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.metrics import silhouette_score

from confluence_ml.algorithms.clustering import compute_clustering_elbow, fit_and_predict_clustering, prepare_clustering_visualization_features
from confluence_ml.datasets.visualization import DATASET_GENERATORS, generate_builtin_dataset
from app.pipeline import VisualizationPipeline


def test_clustering_display_preprocessing_matches_retained_fastapi_pipeline_for_all_local_builtins():
    for dataset_name in DATASET_GENERATORS:
        X, y = generate_builtin_dataset(dataset_name, n_samples=80, noise=0.2)
        actual, metadata = prepare_clustering_visualization_features(X)
        expected, expected_metadata = VisualizationPipeline().process(X, "kmeans", scale=False)

        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
        assert actual.shape == (len(y), 2)
        assert metadata["original_features"] == expected_metadata["original_features"]
        assert metadata["scaled"] is expected_metadata["scaled"] is True
        assert metadata["pca_applied"] is expected_metadata["pca_applied"]
        if metadata["pca_applied"]:
            np.testing.assert_allclose(
                metadata["explained_variance_ratio"],
                expected_metadata["explained_variance_ratio"],
                rtol=1e-12,
                atol=1e-12,
            )


@pytest.mark.parametrize(
    ("algorithm", "parameters", "assignment"),
    [
        ("kmeans", {"n_clusters": 3}, "estimator predict()"),
        ("dbscan", {"eps": 0.8, "min_samples": 4}, "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label"),
        ("agglomerative", {"n_clusters": 3}, "5-nearest-neighbor surrogate for a model without predict()"),
        ("gmm", {"n_clusters": 3}, "estimator predict()"),
        ("spectral", {"n_clusters": 3}, "5-nearest-neighbor surrogate for a model without predict()"),
    ],
)
def test_shared_clustering_visualizations_are_finite_reproducible_and_truthfully_labeled(algorithm, parameters, assignment):
    X, _ = make_blobs(n_samples=72, centers=3, cluster_std=0.65, random_state=42)
    axis = np.linspace(-3.5, 3.5, 16)
    xx, yy = np.meshgrid(axis, axis)

    first_grid, first_metrics = fit_and_predict_clustering(algorithm, parameters, X, xx, yy)
    second_grid, second_metrics = fit_and_predict_clustering(algorithm, parameters, X, xx, yy)

    assert first_grid.shape == xx.shape
    assert np.isfinite(first_grid).all()
    assert np.array_equal(first_grid, second_grid)
    assert first_metrics["grid_assignment"] == assignment
    assert first_metrics["sample_cluster_labels"] == second_metrics["sample_cluster_labels"]
    assert len(first_metrics["sample_cluster_labels"]) == len(X)
    assert set(np.unique(first_grid)).issubset(set(first_metrics["sample_cluster_labels"]))


def test_shared_clustering_rejects_unknown_algorithms():
    X = np.asarray([[0.0, 0.0], [1.0, 1.0]])
    xx, yy = np.meshgrid([0.0, 1.0], [0.0, 1.0])
    with pytest.raises(ValueError, match="Unknown algorithm"):
        fit_and_predict_clustering("unknown", {}, X, xx, yy)


def test_shared_clustering_elbow_is_reproducible_and_bounded():
    X, _ = make_blobs(n_samples=80, centers=3, cluster_std=0.65, random_state=42)
    first = compute_clustering_elbow(X, 2, 5)
    second = compute_clustering_elbow(X, 2, 5)

    assert first == second
    assert first["k_values"] == [2, 3, 4, 5]
    assert len(first["inertias"]) == len(first["silhouettes"]) == 4
    assert all(np.isfinite(value) and value >= 0 for value in first["inertias"])
    assert all(np.isfinite(value) and -1 <= value <= 1 for value in first["silhouettes"])
    for index, clusters in enumerate(first["k_values"]):
        model = KMeans(n_clusters=clusters, random_state=42, n_init=10)
        labels = model.fit_predict(X)
        assert first["inertias"][index] == pytest.approx(float(model.inertia_))
        assert first["silhouettes"][index] == pytest.approx(float(silhouette_score(X, labels)))


def test_shared_clustering_elbow_projects_multifeature_inputs_and_rejects_bad_ranges():
    X, _ = make_blobs(n_samples=60, centers=3, n_features=4, random_state=42)
    result = compute_clustering_elbow(X, 2, 3)
    assert result["k_values"] == [2, 3]
    assert all(np.isfinite(value) for value in result["inertias"] + result["silhouettes"])
    assert compute_clustering_elbow(X, 3, 2) == {"k_values": [], "inertias": [], "silhouettes": []}
    with pytest.raises(ValueError, match="cluster counts"):
        compute_clustering_elbow(X, 1, 2)
