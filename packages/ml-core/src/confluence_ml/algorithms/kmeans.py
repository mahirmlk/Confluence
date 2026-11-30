"""K-Means visualization operations shared by native API and Pyodide."""

from __future__ import annotations

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)


def fit_kmeans_visualization(
    X: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    n_clusters: int,
) -> tuple[np.ndarray, dict[str, float | str]]:
    """Fit the legacy seeded K-Means model and predict its visualization grid.

    Labels are arbitrary cluster identifiers. Metrics describe the fitted
    partition, not semantic classes or agreement with an external target.
    """
    X = np.asarray(X, dtype=float)
    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    if X.ndim != 2 or X.shape[1] != 2 or X.shape[0] < 2:
        raise ValueError("K-Means visualization requires at least two 2D samples.")
    if xx.ndim != 2 or yy.shape != xx.shape or xx.size == 0:
        raise ValueError("K-Means visualization grids must be non-empty matching matrices.")
    if not np.isfinite(X).all() or not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise ValueError("K-Means visualization inputs must be finite.")
    if not isinstance(n_clusters, (int, np.integer)) or not 2 <= n_clusters <= 50:
        raise ValueError("n_clusters must be an integer from 2 to 50.")

    model = KMeans(n_clusters=int(n_clusters), random_state=42, n_init=10)
    labels = model.fit_predict(X)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    label_grid = model.predict(grid_points).reshape(xx.shape).astype(float)
    metrics: dict[str, float | str | list[int]] = {
        "grid_assignment": "estimator predict()",
        "sample_cluster_labels": labels.astype(int).tolist(),
    }
    if len(np.unique(labels)) > 1 and len(np.unique(labels)) < len(labels):
        metrics.update(
            silhouette=float(silhouette_score(X, labels)),
            davies_bouldin=float(davies_bouldin_score(X, labels)),
            calinski_harabasz=float(calinski_harabasz_score(X, labels)),
            inertia=float(model.inertia_),
        )
    return label_grid, metrics
