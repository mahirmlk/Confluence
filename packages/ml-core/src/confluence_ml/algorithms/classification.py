"""Classification operations extracted from the existing backend.

Keep this module narrow: importing the logistic-regression slice must not
import the rest of the estimator registry or server application.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from confluence_ml.sanitize import sanitize_params
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.naive_bayes import GaussianNB
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier


def build_autopsy_classifier(algorithm: str, params: dict | None = None):
    """Build a supported autopsy classifier using existing sklearn semantics.

    Kept separate from the legacy server registry so importing the browser
    worker does not load unrelated estimators or FastAPI modules.
    """
    params = sanitize_params(params if isinstance(params, dict) else {})
    if algorithm == "logistic-regression":
        return build_logistic_regression(params)
    if algorithm == "gaussian-nb":
        from sklearn.naive_bayes import GaussianNB

        return GaussianNB(var_smoothing=params.get("var_smoothing", 1e-9))
    if algorithm == "decision-tree":
        from sklearn.tree import DecisionTreeClassifier

        return DecisionTreeClassifier(
            max_depth=int(params.get("max_depth", 5)), random_state=42
        )
    if algorithm == "knn":
        from sklearn.neighbors import KNeighborsClassifier

        return KNeighborsClassifier(n_neighbors=int(params.get("n_neighbors", 5)))
    if algorithm == "random-forest":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 100)), random_state=42
        )
    raise ValueError(f"Model autopsy does not support algorithm: {algorithm}")


def build_logistic_regression(params: dict | None = None) -> LogisticRegression:
    """Construct the existing logistic-regression estimator."""
    params = sanitize_params(params if isinstance(params, dict) else {})
    return LogisticRegression(
        C=params.get("C", 1.0),
        max_iter=1000,
        random_state=42,
    )


def fit_logistic_probability_grid(
    params: dict | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, LogisticRegression]:
    """Fit logistic regression and return the historical probability grid."""
    model = build_logistic_regression(params)
    model.fit(X_train, y_train)

    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    probabilities = model.predict_proba(grid_points)
    if probabilities.shape[1] == 2:
        prob_grid = probabilities[:, 1].reshape(xx.shape)
    else:
        prob_grid = probabilities.argmax(axis=1).astype(float).reshape(xx.shape)
    return prob_grid, model


def prepare_logistic_visualization_features(X: np.ndarray) -> np.ndarray:
    """Apply the legacy two-dimensional logistic visualization scaling.

    The visualization pipeline always standardizes before plotting, then applies
    its algorithm-specific scaling step for logistic regression. Keep both
    transforms here so native and browser runs share the public API semantics.
    """
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError("The logistic visualization helper requires exactly two features.")
    transformed = StandardScaler().fit_transform(X)
    return StandardScaler().fit_transform(transformed)


def fit_gaussian_nb_probability_grid(
    params: dict | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, GaussianNB]:
    """Fit the existing GaussianNB estimator and return the probability grid."""
    from sklearn.naive_bayes import GaussianNB

    params = sanitize_params(params if isinstance(params, dict) else {})
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    if X_train.ndim != 2 or X_train.shape[1] != 2 or len(X_train) < 2:
        raise ValueError("Gaussian Naive Bayes visualization requires at least two 2D samples.")
    if y_train.ndim != 1 or len(y_train) != len(X_train):
        raise ValueError("Gaussian Naive Bayes labels must match the sample rows.")
    if xx.ndim != 2 or yy.shape != xx.shape or xx.size == 0:
        raise ValueError("Gaussian Naive Bayes grids must be non-empty matching matrices.")
    if not np.isfinite(X_train).all() or not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise ValueError("Gaussian Naive Bayes inputs must be finite.")
    var_smoothing = params.get("var_smoothing", 1e-9)

    model = GaussianNB(var_smoothing=float(var_smoothing))
    model.fit(X_train, y_train)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    probabilities = model.predict_proba(grid_points)
    if probabilities.shape[1] != 2:
        raise ValueError("Gaussian Naive Bayes preview currently requires exactly two classes.")
    return probabilities[:, 1].reshape(xx.shape), model


def fit_decision_tree_probability_grid(
    params: dict | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, DecisionTreeClassifier]:
    """Fit the existing seeded decision tree and return its legacy grid surface."""
    from sklearn.tree import DecisionTreeClassifier

    params = sanitize_params(params if isinstance(params, dict) else {})
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    if X_train.ndim != 2 or X_train.shape[1] != 2 or len(X_train) < 2:
        raise ValueError("Decision tree visualization requires at least two 2D samples.")
    if y_train.ndim != 1 or len(y_train) != len(X_train):
        raise ValueError("Decision tree labels must match the sample rows.")
    if xx.ndim != 2 or yy.shape != xx.shape or xx.size == 0:
        raise ValueError("Decision tree grids must be non-empty matching matrices.")
    if not np.isfinite(X_train).all() or not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise ValueError("Decision tree inputs must be finite.")

    model = DecisionTreeClassifier(max_depth=int(params.get("max_depth", 5)), random_state=42)
    model.fit(X_train, y_train)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    probabilities = model.predict_proba(grid_points)
    if probabilities.shape[1] == 2:
        grid = probabilities[:, 1].reshape(xx.shape)
    else:
        grid = probabilities.argmax(axis=1).astype(float).reshape(xx.shape)
    return grid, model


def fit_random_forest_probability_grid(
    params: dict | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, RandomForestClassifier]:
    """Fit the existing seeded random-forest estimator and return its grid.

    This mirrors the backend registry defaults (bootstrap trees with sqrt
    feature sampling and random_state=42). Input limits belong to the worker
    boundary; this reusable numerical kernel validates shapes and finite data.
    """
    from sklearn.ensemble import RandomForestClassifier

    params = sanitize_params(params if isinstance(params, dict) else {})
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    if X_train.ndim != 2 or X_train.shape[1] != 2 or len(X_train) < 2:
        raise ValueError("Random-forest visualization requires at least two 2D samples.")
    if y_train.ndim != 1 or len(y_train) != len(X_train):
        raise ValueError("Random-forest labels must match the sample rows.")
    if xx.ndim != 2 or yy.shape != xx.shape or xx.size == 0:
        raise ValueError("Random-forest grids must be non-empty matching matrices.")
    if not np.isfinite(X_train).all() or not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise ValueError("Random-forest inputs must be finite.")

    n_estimators = int(params.get("n_estimators", 100))
    if not 1 <= n_estimators <= 100:
        raise ValueError("Random-forest tree count must be between 1 and 100.")
    model = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    model.fit(X_train, y_train)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    probabilities = model.predict_proba(grid_points)
    if probabilities.shape[1] == 2:
        grid = probabilities[:, 1].reshape(xx.shape)
    else:
        grid = probabilities.argmax(axis=1).astype(float).reshape(xx.shape)
    return grid, model


def fit_knn_probability_grid(
    params: dict | None,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, KNeighborsClassifier]:
    """Fit the existing deterministic KNN classifier and return its legacy grid surface."""
    from sklearn.neighbors import KNeighborsClassifier

    params = sanitize_params(params if isinstance(params, dict) else {})
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train)
    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    if X_train.ndim != 2 or X_train.shape[1] != 2 or len(X_train) < 2:
        raise ValueError("KNN visualization requires at least two 2D samples.")
    if y_train.ndim != 1 or len(y_train) != len(X_train):
        raise ValueError("KNN labels must match the sample rows.")
    if xx.ndim != 2 or yy.shape != xx.shape or xx.size == 0:
        raise ValueError("KNN grids must be non-empty matching matrices.")
    if not np.isfinite(X_train).all() or not np.isfinite(xx).all() or not np.isfinite(yy).all():
        raise ValueError("KNN inputs must be finite.")

    n_neighbors = int(params.get("n_neighbors", 5))
    if n_neighbors < 1 or n_neighbors >= len(X_train):
        raise ValueError("KNN neighbor count must be positive and lower than the sample count.")
    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(X_train, y_train)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    probabilities = model.predict_proba(grid_points)
    if probabilities.shape[1] == 2:
        grid = probabilities[:, 1].reshape(xx.shape)
    else:
        grid = probabilities.argmax(axis=1).astype(float).reshape(xx.shape)
    return grid, model
