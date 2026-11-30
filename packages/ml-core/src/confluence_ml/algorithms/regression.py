"""Regression visualization operations shared by native API and Pyodide."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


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


def fit_regression_grid(
    algorithm_name: str,
    hyperparameters: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    """Fit supported existing sklearn regressors and predict a 2D grid."""
    if not isinstance(hyperparameters, dict):
        raise ValueError("Regression hyperparameters must be a plain mapping.")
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
    if algorithm_name == "linear-regression":
        if hyperparameters:
            raise ValueError("Linear regression does not accept hyperparameters.")
        model = LinearRegression()
    elif algorithm_name == "ridge":
        if set(hyperparameters) - {"alpha"}:
            raise ValueError("Ridge accepts only the alpha hyperparameter.")
        alpha = hyperparameters.get("alpha", 1.0)
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) or not np.isfinite(alpha) or not 0 < alpha <= 100:
            raise ValueError("Ridge alpha must be finite and greater than 0 and at most 100.")
        model = Ridge(alpha=float(alpha))
    elif algorithm_name == "lasso":
        if set(hyperparameters) - {"alpha"}:
            raise ValueError("Lasso accepts only the alpha hyperparameter.")
        alpha = hyperparameters.get("alpha", 1.0)
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) or not np.isfinite(alpha) or not 0.01 <= alpha <= 100:
            raise ValueError("Lasso alpha must be finite and between 0.01 and 100.")
        model = Lasso(alpha=float(alpha), max_iter=5000)
    elif algorithm_name == "elastic-net":
        if set(hyperparameters) - {"alpha", "l1_ratio"}:
            raise ValueError("ElasticNet accepts only alpha and l1_ratio.")
        alpha = hyperparameters.get("alpha", 1.0)
        l1_ratio = hyperparameters.get("l1_ratio", 0.5)
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) or not np.isfinite(alpha) or not 0.01 <= alpha <= 100:
            raise ValueError("ElasticNet alpha must be finite and between 0.01 and 100.")
        if isinstance(l1_ratio, (bool, np.bool_)) or not isinstance(l1_ratio, (int, float, np.integer, np.floating)) or not np.isfinite(l1_ratio) or not 0 <= l1_ratio <= 1:
            raise ValueError("ElasticNet l1_ratio must be finite and between 0 and 1.")
        model = ElasticNet(alpha=float(alpha), l1_ratio=float(l1_ratio), max_iter=5000)
    elif algorithm_name in {"svr-linear", "svr-rbf", "svr-poly"}:
        allowed = {"C", "degree"} if algorithm_name == "svr-poly" else {"C"}
        if set(hyperparameters) - allowed:
            raise ValueError("SVR accepts only C, and polynomial SVR also accepts degree.")
        c = hyperparameters.get("C", 1.0)
        if isinstance(c, (bool, np.bool_)) or not isinstance(c, (int, float, np.integer, np.floating)) or not np.isfinite(c) or not 0.01 <= c <= 100:
            raise ValueError("SVR C must be finite and between 0.01 and 100.")
        if algorithm_name == "svr-poly":
            degree = hyperparameters.get("degree", 3)
            if isinstance(degree, (bool, np.bool_)) or not isinstance(degree, (int, np.integer)) or not 2 <= degree <= 5:
                raise ValueError("Polynomial SVR degree must be an integer from 2 to 5.")
            model = SVR(C=float(c), kernel="poly", degree=int(degree))
        else:
            model = SVR(C=float(c), kernel="linear" if algorithm_name == "svr-linear" else "rbf")
    elif algorithm_name == "decision-tree-regressor":
        if set(hyperparameters) - {"max_depth"}:
            raise ValueError("Decision Tree Regressor accepts only max_depth.")
        max_depth = hyperparameters.get("max_depth", 5)
        if isinstance(max_depth, (bool, np.bool_)) or not isinstance(max_depth, (int, np.integer)) or not 1 <= max_depth <= 20:
            raise ValueError("Decision Tree Regressor max_depth must be an integer from 1 to 20.")
        model = DecisionTreeRegressor(max_depth=int(max_depth), random_state=42)
    else:
        raise ValueError(f"Unsupported local regression algorithm: {algorithm_name}.")
    model.fit(X, y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    return model.predict(grid_points).reshape(xx.shape)


def fit_linear_regression_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    """Backward-compatible call for the existing LinearRegression slice."""
    return fit_regression_grid("linear-regression", {}, X_train, y_train, xx, yy)
