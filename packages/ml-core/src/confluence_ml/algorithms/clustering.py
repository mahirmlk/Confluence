"""Existing seeded clustering visualizations shared by FastAPI and Pyodide."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import AgglomerativeClustering, DBSCAN, KMeans, SpectralClustering
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import KNeighborsClassifier

from confluence_ml.algorithms.kmeans import fit_kmeans_visualization
from confluence_ml.sanitize import sanitize_params


def prepare_clustering_visualization_features(X: np.ndarray) -> tuple[np.ndarray, dict]:
    """Match the legacy visualization space used by the FastAPI clustering route.

    The historical pipeline standardizes every input before its 2D branch, then
    applies a seeded two-component PCA only when more than two features exist.
    Clustering itself receives this display space without a second scaler.
    """
    values = np.asarray(X, dtype=np.float64)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2 or not np.isfinite(values).all():
        raise ValueError("Clustering visualization needs a finite sample matrix with at least two rows and two features.")

    from sklearn.preprocessing import StandardScaler

    scaled = StandardScaler().fit_transform(values)
    metadata = {
        "original_features": int(values.shape[1]),
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": values.shape[1] > 2,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
    }
    if values.shape[1] > 2:
        from sklearn.decomposition import PCA

        reducer = PCA(n_components=2, random_state=42)
        display = reducer.fit_transform(scaled)
        ratios = [float(value) for value in reducer.explained_variance_ratio_]
        metadata["explained_variance_ratio"] = ratios
        metadata["total_variance_explained"] = float(sum(ratios))
    else:
        display = scaled
    return display, metadata


def compute_clustering_elbow(
    X: np.ndarray,
    k_min: int = 2,
    k_max: int = 10,
) -> dict[str, list[float] | list[int]]:
    """Return the historical deterministic K-Means inertia/silhouette sweep.

    Inputs with more than two features are projected to two components before
    fitting, matching the legacy API route. A silhouette score is undefined
    for a degenerate partition; that point is reported as 0.0, as before.
    """
    values = np.asarray(X, dtype=float)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 1 or not np.isfinite(values).all():
        raise ValueError("Elbow analysis needs a finite two-dimensional sample matrix.")
    if type(k_min) is not int or type(k_max) is not int or not 2 <= k_min <= 15 or not 2 <= k_max <= 15:
        raise ValueError("Elbow cluster counts must be integers from 2 to 15.")
    # The legacy API returned empty arrays when the requested lower bound
    # exceeded the upper bound; retain that response contract during migration.
    if k_max < k_min:
        return {"k_values": [], "inertias": [], "silhouettes": []}

    if values.shape[1] > 2:
        from sklearn.decomposition import PCA

        values = PCA(n_components=2, random_state=42).fit_transform(values)

    from sklearn.metrics import silhouette_score

    k_values = list(range(k_min, k_max + 1))
    inertias: list[float] = []
    silhouettes: list[float] = []
    for clusters in k_values:
        model = KMeans(n_clusters=clusters, random_state=42, n_init=10)
        labels = model.fit_predict(values)
        inertias.append(float(model.inertia_))
        try:
            silhouettes.append(float(silhouette_score(values, labels)))
        except ValueError:
            silhouettes.append(0.0)

    return {"k_values": k_values, "inertias": inertias, "silhouettes": silhouettes}


CLUSTERING_ALGORITHMS = {
    "kmeans": lambda params, n_clusters: KMeans(n_clusters=n_clusters, random_state=42, n_init=10),
    "dbscan": lambda params, n_clusters: DBSCAN(
        eps=params.get("eps", 0.5), min_samples=params.get("min_samples", 5)
    ),
    "agglomerative": lambda params, n_clusters: AgglomerativeClustering(n_clusters=n_clusters),
    "gmm": lambda params, n_clusters: GaussianMixture(n_components=n_clusters, random_state=42),
    "spectral": lambda params, n_clusters: SpectralClustering(n_clusters=n_clusters, random_state=42, affinity="rbf"),
}


def fit_and_predict_clustering(
    algorithm_name: str,
    params: dict,
    X: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, dict]:
    """Fit the existing clustering estimator and project its partition to a grid.

    Algorithms without an estimator ``predict`` method use the historical
    five-nearest-neighbor surrogate; the metric identifies that approximation.
    Cluster IDs remain arbitrary and never inherit the dataset's target labels.
    """
    params = sanitize_params(params)
    n_clusters = min(max(int(params.get("n_clusters", 3)), 2), 50)

    if algorithm_name not in CLUSTERING_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    if algorithm_name == "kmeans":
        return fit_kmeans_visualization(X, xx, yy, n_clusters)

    grid_points = np.column_stack([xx.ravel(), yy.ravel()])

    if algorithm_name == "dbscan":
        model = CLUSTERING_ALGORITHMS[algorithm_name](params, n_clusters)
        labels = model.fit_predict(X)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X, labels)
        grid_labels = knn.predict(grid_points)
        label_grid = grid_labels.reshape(xx.shape)
        grid_assignment = "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label"
    elif algorithm_name == "gmm":
        model = CLUSTERING_ALGORITHMS[algorithm_name](params, n_clusters)
        labels = model.fit_predict(X)
        grid_labels = model.predict(grid_points)
        label_grid = grid_labels.reshape(xx.shape)
        grid_assignment = "estimator predict()"
    elif algorithm_name == "spectral":
        model = CLUSTERING_ALGORITHMS[algorithm_name](params, n_clusters)
        labels = model.fit_predict(X)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X, labels)
        grid_labels = knn.predict(grid_points)
        label_grid = grid_labels.reshape(xx.shape)
        grid_assignment = "5-nearest-neighbor surrogate for a model without predict()"
    else:
        model = CLUSTERING_ALGORITHMS[algorithm_name](params, n_clusters)
        labels = model.fit_predict(X)
        knn = KNeighborsClassifier(n_neighbors=5)
        knn.fit(X, labels)
        grid_labels = knn.predict(grid_points)
        label_grid = grid_labels.reshape(xx.shape)
        grid_assignment = "5-nearest-neighbor surrogate for a model without predict()"

    metrics = {
        "grid_assignment": grid_assignment,
        "sample_cluster_labels": np.asarray(labels, dtype=int).tolist(),
    }
    # Noise (-1) and a one-cluster fit make the partition metrics undefined.
    if len(set(labels)) > 1 and -1 not in labels:
        from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_score

        metrics["silhouette"] = float(silhouette_score(X, labels))
        metrics["davies_bouldin"] = float(davies_bouldin_score(X, labels))
        metrics["calinski_harabasz"] = float(calinski_harabasz_score(X, labels))
        if hasattr(model, "inertia_"):
            metrics["inertia"] = float(model.inertia_)

    return label_grid.astype(float), metrics
