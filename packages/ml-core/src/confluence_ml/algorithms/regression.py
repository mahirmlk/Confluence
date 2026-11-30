"""Regression visualization operations shared by native API and Pyodide."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LinearRegression


def prepare_regression_visualization_features(X: np.ndarray) -> tuple[np.ndarray, dict]:
    """Mirror VisualizationPipeline.process for the 2D linear-regression path."""
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] != 2 or X.shape[0] < 2:
        raise ValueError("Regression visualization requires at least two 2D samples.")
    if not np.isfinite(X).all():
        raise ValueError("Regression visualization features must be finite.")
    transformed = StandardScaler().fit_transform(X)
    metadata = {
        "original_features": 2,
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": False,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
    }
    return transformed, metadata


def fit_linear_regression_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    """Fit the existing sklearn LinearRegression and predict a 2D grid."""
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=float)
    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    if X.ndim != 2 or X.shape[1] != 2 or y.shape != (X.shape[0],) or X.shape[0] < 2:
        raise ValueError("Linear regression requires matching 2D features and targets.")
    if xx.ndim != 2 or yy.shape != xx.shape or xx.size == 0:
        raise ValueError("Regression visualization grids must be non-empty matching matrices.")
    if not all(np.isfinite(value).all() for value in (X, y, xx, yy)):
        raise ValueError("Regression visualization inputs must be finite.")
    model = LinearRegression()
    model.fit(X, y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    return model.predict(grid_points).reshape(xx.shape)
