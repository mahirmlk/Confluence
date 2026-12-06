"""PCA Explorer calculation shared by the API and the Pyodide worker."""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import PCA


def explore_pca(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    n_components: int = 2,
) -> dict:
    """Return the historical unscaled PCA projection, variance and loadings."""
    values = np.asarray(X, dtype=np.float64)
    labels = np.asarray(y)
    if values.ndim != 2 or values.shape[0] < 2 or values.shape[1] < 2:
        raise ValueError("PCA Explorer requires at least two rows and two numeric features.")
    if labels.ndim != 1 or len(labels) != len(values):
        raise ValueError("PCA Explorer labels must contain one value per row.")
    if not np.isfinite(values).all():
        raise ValueError("PCA Explorer features must be finite.")
    names = list(feature_names)
    if len(names) != values.shape[1]:
        names = [f"Feature {index + 1}" for index in range(values.shape[1])]

    model = PCA()
    projected = model.fit_transform(values)
    n_comp = min(int(n_components), values.shape[1], values.shape[0])
    variance = model.explained_variance_ratio_
    cumulative = np.cumsum(variance)
    contributions = []
    for component in range(n_comp):
        loadings = [
            {
                "feature": name,
                "loading": round(float(model.components_[component, index]), 4),
                "abs_loading": round(float(abs(model.components_[component, index])), 4),
            }
            for index, name in enumerate(names)
        ]
        loadings.sort(key=lambda entry: entry["abs_loading"], reverse=True)
        contributions.append({
            "pc": component + 1,
            "variance_explained": round(float(variance[component]), 4),
            "contributions": loadings,
        })

    return {
        "embedding": projected[:, :n_comp].tolist(),
        "labels": labels.tolist(),
        "feature_names": names,
        "n_components": n_comp,
        "total_variance_explained": round(float(cumulative[n_comp - 1]), 4),
        "variance_per_component": [round(float(value), 4) for value in variance[:n_comp]],
        "cumulative_variance": [round(float(value), 4) for value in cumulative[:n_comp]],
        "all_variance": [round(float(value), 4) for value in variance],
        "feature_contributions": contributions,
    }
