"""Regression visualization operations shared by native API and Pyodide."""

from __future__ import annotations

from collections.abc import Callable
import numpy as np
from sklearn.decomposition import PCA
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor


def prepare_regression_visualization_features(
    X: np.ndarray, algorithm_name: str = "linear-regression", dataset_name: str | None = None
) -> tuple[np.ndarray, dict]:
    """Mirror the existing VisualizationPipeline's scaling and PCA behavior."""
    from sklearn.preprocessing import StandardScaler

    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] < 2 or X.shape[0] < 2:
        raise ValueError("Regression visualization requires at least two samples and two numeric features.")
    if not np.isfinite(X).all():
        raise ValueError("Regression visualization features must be finite.")
    scaled = StandardScaler().fit_transform(X)
    pca_applied = X.shape[1] > 2
    pca = PCA(n_components=2, random_state=42) if pca_applied else None
    transformed = pca.fit_transform(scaled) if pca is not None else scaled
    if not pca_applied and algorithm_name in {
        "svr-linear", "svr-rbf", "svr-poly", "knn-regressor",
        "mlp-regressor", "gaussian-process-regressor",
    }:
        transformed = StandardScaler().fit_transform(transformed)
    metadata = {
        "original_features": int(X.shape[1]),
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": pca_applied,
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist() if pca is not None else None,
        "total_variance_explained": float(pca.explained_variance_ratio_.sum()) if pca is not None else None,
    }
    if dataset_name == "diabetes":
        metadata["feature_names"] = ["BMI (standardized)", "S5 (standardized)"]
    elif dataset_name == "diabetes-full":
        metadata["feature_names"] = ["Principal component 1", "Principal component 2"]
    return transformed, metadata


def build_regression_estimator(algorithm_name: str, hyperparameters: dict, training_rows: int = 1000):
    """Build the existing seeded regression estimator after validating its parameters."""
    if not isinstance(hyperparameters, dict):
        raise ValueError("Regression hyperparameters must be a plain mapping.")
    if not isinstance(training_rows, (int, np.integer)) or isinstance(training_rows, (bool, np.bool_)) or training_rows < 2:
        raise ValueError("Regression estimators require at least two training rows.")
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
    elif algorithm_name == "knn-regressor":
        if set(hyperparameters) - {"n_neighbors"}:
            raise ValueError("KNN Regressor accepts only the n_neighbors hyperparameter.")
        n_neighbors = hyperparameters.get("n_neighbors", 5)
        if isinstance(n_neighbors, (bool, np.bool_)) or not isinstance(n_neighbors, (int, np.integer)) or not 1 <= n_neighbors <= min(30, training_rows):
            raise ValueError("KNN Regressor n_neighbors must be an integer from 1 to the smaller of 30 or the number of training rows.")
        model = KNeighborsRegressor(n_neighbors=int(n_neighbors))
    elif algorithm_name in {"random-forest-regressor", "gradient-boosting-regressor"}:
        if set(hyperparameters) - {"n_estimators"}:
            raise ValueError("Tree ensemble regressors accept only the n_estimators hyperparameter.")
        n_estimators = hyperparameters.get("n_estimators", 100)
        if isinstance(n_estimators, (bool, np.bool_)) or not isinstance(n_estimators, (int, np.integer)) or not 1 <= n_estimators <= 200:
            raise ValueError("Tree ensemble n_estimators must be an integer from 1 to 200.")
        if algorithm_name == "random-forest-regressor":
            model = RandomForestRegressor(n_estimators=int(n_estimators), random_state=42)
        else:
            model = GradientBoostingRegressor(n_estimators=int(n_estimators), random_state=42)
    elif algorithm_name == "gaussian-process-regressor":
        if set(hyperparameters) - {"alpha"}:
            raise ValueError("Gaussian Process Regressor accepts only the alpha hyperparameter.")
        alpha = hyperparameters.get("alpha", 1e-3)
        if isinstance(alpha, (bool, np.bool_)) or not isinstance(alpha, (int, float, np.integer, np.floating)) or not np.isfinite(alpha) or not 1e-4 <= alpha <= 1:
            raise ValueError("Gaussian Process alpha must be finite and between 0.0001 and 1.")
        model = GaussianProcessRegressor(
            kernel=ConstantKernel(1.0) * RBF(1.0), alpha=float(alpha), random_state=42
        )
    elif algorithm_name == "mlp-regressor":
        if set(hyperparameters) - {"hidden_layer_sizes"}:
            raise ValueError("MLP Regressor accepts only the hidden_layer_sizes hyperparameter.")
        hidden_layer_sizes = hyperparameters.get("hidden_layer_sizes", 100)
        if isinstance(hidden_layer_sizes, (bool, np.bool_)) or not isinstance(hidden_layer_sizes, (int, np.integer)) or not 1 <= hidden_layer_sizes <= 200:
            raise ValueError("MLP Regressor hidden_layer_sizes must be an integer from 1 to 200.")
        model = MLPRegressor(
            hidden_layer_sizes=(int(hidden_layer_sizes),), max_iter=500, random_state=42
        )
    else:
        raise ValueError(f"Unsupported local regression algorithm: {algorithm_name}.")
    return model


def fit_regression_grid(
    algorithm_name: str,
    hyperparameters: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
    *,
    return_uncertainty: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray | None]:
    """Fit supported existing sklearn regressors and predict a 2D grid."""
    X = np.asarray(X_train, dtype=float)
    y = np.asarray(y_train, dtype=float)
    xx = np.asarray(xx, dtype=float)
    yy = np.asarray(yy, dtype=float)
    if X.ndim != 2 or X.shape[1] != 2 or y.shape != (X.shape[0],) or X.shape[0] < 2:
        raise ValueError("Regression visualization requires matching 2D features and targets.")
    if xx.ndim != 2 or yy.shape != xx.shape or xx.size == 0:
        raise ValueError("Regression visualization grids must be non-empty matching matrices.")
    if not all(np.isfinite(value).all() for value in (X, y, xx, yy)):
        raise ValueError("Regression visualization inputs must be finite.")
    model = build_regression_estimator(algorithm_name, hyperparameters, X.shape[0])
    model.fit(X, y)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    uncertainty_grid = None
    if algorithm_name == "gaussian-process-regressor" and return_uncertainty:
        predictions, uncertainty = model.predict(grid_points, return_std=True)
        uncertainty_grid = uncertainty.reshape(xx.shape)
    else:
        predictions = model.predict(grid_points)
    prediction_grid = predictions.reshape(xx.shape)
    if not np.isfinite(prediction_grid).all() or (uncertainty_grid is not None and (not np.isfinite(uncertainty_grid).all() or (uncertainty_grid < 0).any())):
        raise ValueError("Regression predictions and posterior standard deviations must be finite and standard deviations non-negative.")
    if return_uncertainty:
        return prediction_grid, uncertainty_grid
    return prediction_grid


def compute_regression_metrics(
    algorithm_name: str,
    hyperparameters: dict,
    dataset_name: str,
    *,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    """Return the legacy shuffled five-fold out-of-fold regression metrics."""
    from confluence_ml.datasets.regression import make_regression_dataset

    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)) or not 10 <= n_samples <= 1000:
        raise ValueError("Regression metrics require between 10 and 1,000 samples.")
    X, y = make_regression_dataset(dataset_name, n_samples=int(n_samples), noise=noise)
    smallest_training_fold = len(X) - int(np.ceil(len(X) / 5))
    model = build_regression_estimator(algorithm_name, hyperparameters, smallest_training_fold)
    predictions = cross_val_predict(model, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42))
    mse = float(mean_squared_error(y, predictions))
    residuals = y - predictions
    return {
        "r2": float(r2_score(y, predictions)),
        "mse": mse,
        "rmse": float(np.sqrt(mse)),
        "mae": float(mean_absolute_error(y, predictions)),
        "residuals": residuals.tolist(),
        "predicted": predictions.tolist(),
        "actual": y.tolist(),
    }


def compute_regression_learning_curve_from_data(
    algorithm_name: str,
    hyperparameters: dict,
    X: np.ndarray,
    y: np.ndarray,
    *,
    steps: int = 10,
    random_state: int = 42,
    estimator_factory: Callable[[dict], object] | None = None,
) -> dict:
    """Compute the legacy shuffled-KFold R² learning curve over supplied rows.

    Keeping this data-accepting kernel lets the API retain its existing dataset
    registry while the browser uses only explicitly bundled, reproducible data.
    Each training size is selected from one seeded permutation, then evaluated
    with a fresh shuffled KFold, matching the historical endpoint semantics.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (X.shape[0],) or X.shape[0] < 10 or X.shape[1] < 1:
        raise ValueError("Regression learning curves require at least 10 matching feature rows and targets.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Regression learning-curve inputs must be finite.")
    if isinstance(steps, (bool, np.bool_)) or not isinstance(steps, (int, np.integer)) or not 2 <= steps <= 10:
        raise ValueError("Regression learning curves support 2 to 10 training-size steps.")
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)) or not 0 <= random_state <= 0xFFFFFFFF:
        raise ValueError("Regression learning-curve random_state must be an integer from 0 to 2^32 - 1.")

    n = len(X)
    sample_order = np.random.RandomState(int(random_state)).permutation(n)
    train_sizes: list[int] = []
    train_scores: list[float] = []
    validation_scores: list[float] = []
    for fraction in np.linspace(0.1, 1.0, int(steps)):
        size = min(n, max(10, int(n * fraction)))
        train_sizes.append(size)
        selected = sample_order[:size]
        X_subset, y_subset = X[selected], y[selected]
        splitter = KFold(n_splits=min(5, size), shuffle=True, random_state=42)
        fold_train_scores: list[float] = []
        fold_validation_scores: list[float] = []
        for train_index, validation_index in splitter.split(X_subset):
            X_train, X_validation = X_subset[train_index], X_subset[validation_index]
            y_train, y_validation = y_subset[train_index], y_subset[validation_index]
            estimator = estimator_factory(hyperparameters) if estimator_factory else build_regression_estimator(
                algorithm_name, hyperparameters, len(train_index)
            )
            estimator.fit(X_train, y_train)
            fold_train_scores.append(float(r2_score(y_train, estimator.predict(X_train))))
            fold_validation_scores.append(float(r2_score(y_validation, estimator.predict(X_validation))))
        train_scores.append(float(np.mean(fold_train_scores)))
        validation_scores.append(float(np.mean(fold_validation_scores)))
    if not np.isfinite(train_scores).all() or not np.isfinite(validation_scores).all():
        raise ValueError("Regression learning-curve scores must be finite.")
    return {"train_sizes": train_sizes, "train_scores": train_scores, "validation_scores": validation_scores}


def compute_regression_cross_validation_from_data(
    algorithm_name: str,
    hyperparameters: dict,
    X: np.ndarray,
    y: np.ndarray,
    *,
    n_folds: int = 5,
    random_state: int = 42,
    estimator_factory: Callable[[dict], object] | None = None,
) -> dict:
    """Compute shuffled KFold regression scores over supplied rows."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    if X.ndim != 2 or y.shape != (X.shape[0],) or X.shape[0] < 10 or X.shape[1] < 1:
        raise ValueError("Regression cross-validation requires at least 10 matching feature rows and targets.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Regression cross-validation inputs must be finite.")
    if isinstance(n_folds, (bool, np.bool_)) or not isinstance(n_folds, (int, np.integer)) or not 3 <= n_folds <= min(10, len(X)):
        raise ValueError("Regression cross-validation folds must be from 3 to 10 and no greater than the row count.")
    if isinstance(random_state, (bool, np.bool_)) or not isinstance(random_state, (int, np.integer)) or not 0 <= random_state <= 0xFFFFFFFF:
        raise ValueError("Regression cross-validation random_state must be an integer from 0 to 2^32 - 1.")

    folds: list[dict] = []
    splitter = KFold(n_splits=int(n_folds), shuffle=True, random_state=int(random_state))
    for fold_index, (train_index, test_index) in enumerate(splitter.split(X), start=1):
        estimator = estimator_factory(hyperparameters) if estimator_factory else build_regression_estimator(
            algorithm_name, hyperparameters, len(train_index)
        )
        estimator.fit(X[train_index], y[train_index])
        prediction = np.asarray(estimator.predict(X[test_index]), dtype=float)
        r2 = float(r2_score(y[test_index], prediction))
        mse = float(mean_squared_error(y[test_index], prediction))
        if not np.isfinite(r2) or not np.isfinite(mse):
            raise ValueError("Regression fold metrics must be finite.")
        folds.append({"fold": fold_index, "r2": r2, "mse": mse})
    r2_scores = [fold["r2"] for fold in folds]
    return {"folds": folds, "mean_r2": float(np.mean(r2_scores)), "std_r2": float(np.std(r2_scores))}


def fit_linear_regression_grid(
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> np.ndarray:
    """Backward-compatible call for the existing LinearRegression slice."""
    return fit_regression_grid("linear-regression", {}, X_train, y_train, xx, yy)
