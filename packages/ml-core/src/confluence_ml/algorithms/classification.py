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


def run_uploaded_classification_visualization(
    X: np.ndarray,
    y: np.ndarray,
    algorithm: str,
    params: dict | None = None,
    resolution: int = 80,
) -> dict:
    """Run the existing two-feature classifier on explicitly mapped CSV data.

    This is a visualization run over all selected, complete rows, matching the
    legacy prediction surface semantics. It does not produce a holdout score.
    """
    from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 2 or len(X) < 10 or len(X) > 1_000:
        raise ValueError("Uploaded local classification requires 10 to 1,000 rows and exactly two selected numeric features.")
    if y.ndim != 1 or len(y) != len(X) or len(np.unique(y)) < 2 or len(np.unique(y)) > 10:
        raise ValueError("The selected target must contain 2 to 10 classes and match the selected feature rows.")
    if algorithm == "gaussian-nb" and len(np.unique(y)) != 2:
        raise ValueError("The extracted Gaussian Naive Bayes visualization currently supports binary targets only.")
    if not np.isfinite(X).all() or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Mapped feature values must be finite and target labels must be integer class codes.")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or not 20 <= resolution <= 120:
        raise ValueError("Uploaded local grid resolution must be between 20 and 120.")

    params = params if isinstance(params, dict) else {}
    if algorithm == "logistic-regression":
        X_display = prepare_logistic_visualization_features(X)
        fit = fit_logistic_probability_grid
    elif algorithm == "gaussian-nb":
        from sklearn.preprocessing import StandardScaler
        X_display = StandardScaler().fit_transform(X)
        fit = fit_gaussian_nb_probability_grid
    elif algorithm == "decision-tree":
        from sklearn.preprocessing import StandardScaler
        X_display = StandardScaler().fit_transform(X)
        fit = fit_decision_tree_probability_grid
    elif algorithm == "knn":
        from sklearn.preprocessing import StandardScaler
        X_display = StandardScaler().fit_transform(X)
        fit = fit_knn_probability_grid
    elif algorithm == "random-forest":
        from sklearn.preprocessing import StandardScaler
        X_display = StandardScaler().fit_transform(X)
        fit = fit_random_forest_probability_grid
    else:
        raise ValueError("The local uploaded-data pilot supports five reviewed classifiers.")

    bounds = compute_grid_bounds(X_display)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
    grid, _model = fit(params, X_display, y, xx, yy)
    grid = np.asarray(grid, dtype=np.float64)
    if grid.shape != xx.shape or not np.isfinite(grid).all():
        raise ValueError("The fitted classifier returned a malformed or non-finite decision surface.")
    if len(np.unique(y)) == 2:
        if np.any(grid < 0.0) or np.any(grid > 1.0):
            raise ValueError("Binary decision-surface probabilities must lie between zero and one.")
    elif np.any(grid < 0) or np.any(grid >= len(np.unique(y))) or not np.equal(grid, np.floor(grid)).all():
        raise ValueError("Multiclass decision-surface cells must be valid encoded class indices.")
    return {
        "grid": grid.tolist(),
        "points_x": X_display.tolist(),
        "points_y": y.astype(np.float64).tolist(),
        "grid_bounds": {"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
        "viz_metadata": {"original_features": 2, "displayed_dimensions": 2, "scaled": True, "pca_applied": False, "explained_variance_ratio": None, "total_variance_explained": None},
    }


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
