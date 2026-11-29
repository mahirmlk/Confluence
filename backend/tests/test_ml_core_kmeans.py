import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.preprocessing import StandardScaler

from app.algorithms.clustering import fit_and_predict_clustering
from app.pipeline import VisualizationPipeline
from confluence_ml.algorithms.kmeans import fit_kmeans_visualization
from confluence_ml.datasets.synthetic import make_blobs_dataset
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid


def test_shared_kmeans_path_matches_legacy_pipeline_partition_and_metrics():
    X, y = make_blobs_dataset(n_samples=120, noise=0.5, n_classes=2)
    transformed, metadata = VisualizationPipeline().process(X, "kmeans", scale=False)
    np.testing.assert_allclose(
        transformed, StandardScaler().fit_transform(X), rtol=0.0, atol=1e-14
    )
    assert metadata["scaled"] is True
    assert metadata["pca_applied"] is False

    bounds = compute_grid_bounds(transformed)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), 30)
    actual_grid, actual_metrics = fit_and_predict_clustering(
        "kmeans", {"n_clusters": 3}, transformed, xx, yy
    )

    # Recreate the pre-extraction API model as an independent reference.
    legacy_model = KMeans(n_clusters=3, random_state=42, n_init=10)
    legacy_labels = legacy_model.fit_predict(transformed)
    legacy_grid = legacy_model.predict(np.column_stack([xx.ravel(), yy.ravel()])).reshape(xx.shape)
    assert adjusted_rand_score(
        legacy_grid.ravel(), actual_grid.ravel().astype(int)
    ) == 1.0
    assert actual_metrics["grid_assignment"] == "estimator predict()"
    assert np.isclose(actual_metrics["inertia"], legacy_model.inertia_, rtol=1e-12)
    assert np.isclose(actual_metrics["silhouette"], silhouette_score(transformed, legacy_labels), rtol=1e-12)
    assert np.isclose(actual_metrics["davies_bouldin"], davies_bouldin_score(transformed, legacy_labels), rtol=1e-12)
    assert np.isclose(actual_metrics["calinski_harabasz"], calinski_harabasz_score(transformed, legacy_labels), rtol=1e-12)
    assert actual_grid.shape == (30, 30)
    assert y.shape == (120,)  # the API colors points by source class, not cluster ID.


def test_kmeans_visualization_rejects_malformed_and_nonfinite_inputs():
    xx, yy = np.meshgrid(np.arange(2.0), np.arange(2.0))
    with np.testing.assert_raises_regex(ValueError, "finite"):
        fit_kmeans_visualization(np.array([[0.0, np.nan], [1.0, 1.0]]), xx, yy, 2)
    with np.testing.assert_raises_regex(ValueError, "grids"):
        fit_kmeans_visualization(np.array([[0.0, 0.0], [1.0, 1.0]]), xx, yy[:, :1], 2)
    with np.testing.assert_raises_regex(ValueError, "n_clusters"):
        fit_kmeans_visualization(np.array([[0.0, 0.0], [1.0, 1.0]]), xx, yy, 1)
