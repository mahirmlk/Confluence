"""Classification operations extracted from the existing backend.

Keep this module narrow: importing the logistic-regression slice must not
import the rest of the estimator registry or server application.
"""

from __future__ import annotations

import numpy as np
import time
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from confluence_ml.sanitize import sanitize_params
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid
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
    if algorithm not in AUTOPSY_CLASSIFIER_NAMES:
        raise ValueError(f"Model autopsy does not support algorithm: {algorithm}")
    return build_classification_estimator(algorithm, params)


def build_logistic_regression(params: dict | None = None) -> LogisticRegression:
    """Construct the existing logistic-regression estimator."""
    params = sanitize_params(params if isinstance(params, dict) else {})
    return LogisticRegression(
        C=params.get("C", 1.0),
        max_iter=1000,
        random_state=42,
    )


CLASSIFICATION_ALGORITHM_NAMES = (
    "logistic-regression", "knn", "decision-tree", "rbf-svm", "linear-svm",
    "poly-svm", "random-forest", "extra-trees", "adaboost",
    "gradient-boosting", "gaussian-nb", "qda", "gp-classifier",
    "perceptron", "mlp",
)
AUTOPSY_CLASSIFIER_NAMES = tuple(
    name for name in CLASSIFICATION_ALGORITHM_NAMES if name not in {"gp-classifier", "mlp"}
)
SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS = frozenset({
    "logistic-regression", "linear-svm", "rbf-svm", "poly-svm", "knn",
    "mlp", "perceptron", "gp-classifier",
})


def build_classification_estimator(algorithm: str, params: dict | None = None):
    """Construct one of the existing classifier registry estimators.

    Defaults and seeds intentionally match the FastAPI registry. Imports stay
    lazy so the lightweight logistic worker path does not load every estimator.
    """
    values = sanitize_params(params if isinstance(params, dict) else {})
    if algorithm == "logistic-regression":
        return build_logistic_regression(values)
    if algorithm == "knn":
        from sklearn.neighbors import KNeighborsClassifier
        return KNeighborsClassifier(n_neighbors=int(values.get("n_neighbors", 5)))
    if algorithm == "decision-tree":
        from sklearn.tree import DecisionTreeClassifier
        return DecisionTreeClassifier(max_depth=int(values.get("max_depth", 5)), random_state=42)
    if algorithm in {"rbf-svm", "linear-svm", "poly-svm"}:
        from sklearn.svm import SVC
        kernel = {"rbf-svm": "rbf", "linear-svm": "linear", "poly-svm": "poly"}[algorithm]
        return SVC(C=values.get("C", 1.0), kernel=kernel,
                   degree=int(values.get("degree", 3)), probability=True, random_state=42)
    if algorithm in {"random-forest", "extra-trees", "adaboost", "gradient-boosting"}:
        from sklearn.ensemble import AdaBoostClassifier, ExtraTreesClassifier, GradientBoostingClassifier, RandomForestClassifier
        estimators = {
            "random-forest": RandomForestClassifier,
            "extra-trees": ExtraTreesClassifier,
            "adaboost": AdaBoostClassifier,
            "gradient-boosting": GradientBoostingClassifier,
        }
        default_estimators = 50 if algorithm == "adaboost" else 100
        return estimators[algorithm](n_estimators=int(values.get("n_estimators", default_estimators)), random_state=42)
    if algorithm == "gaussian-nb":
        from sklearn.naive_bayes import GaussianNB
        return GaussianNB(var_smoothing=values.get("var_smoothing", 1e-9))
    if algorithm == "qda":
        from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis
        return QuadraticDiscriminantAnalysis(reg_param=values.get("reg_param", 0.01))
    if algorithm == "gp-classifier":
        from sklearn.gaussian_process import GaussianProcessClassifier
        from sklearn.gaussian_process.kernels import RBF
        return GaussianProcessClassifier(kernel=RBF(values.get("length_scale", 1.0)), random_state=42, max_iter_predict=200)
    if algorithm == "perceptron":
        from sklearn.calibration import CalibratedClassifierCV
        from sklearn.linear_model import Perceptron
        return CalibratedClassifierCV(Perceptron(alpha=values.get("alpha", 0.0001), max_iter=1000, random_state=42), cv=3)
    if algorithm == "mlp":
        from sklearn.neural_network import MLPClassifier
        return MLPClassifier(hidden_layer_sizes=(int(values.get("hidden_layer_sizes", 100)),), max_iter=500, random_state=42)
    raise ValueError(f"Unknown classification algorithm: {algorithm}")


RACE_CLASSIFIER_NAMES = frozenset(CLASSIFICATION_ALGORITHM_NAMES)


def run_classification_benchmark(X: np.ndarray, y: np.ndarray, algorithms: list[str]) -> list[dict]:
    """Measure seeded holdout accuracy and runtime for the existing estimator registry.

    Python process memory tracing is intentionally not copied into this local
    API: Pyodide does not expose a comparable per-fit memory measurement.
    """
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or len(X) != len(y) or len(X) < 10:
        raise ValueError("Benchmark data must contain at least 10 aligned rows and labels.")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    results = []
    for algorithm in algorithms:
        started = time.perf_counter()
        try:
            model = build_classification_estimator(algorithm, {})
            model.fit(X_train, y_train)
            trained = time.perf_counter()
            for _ in range(10):
                model.predict(X_test[:10])
            predicted = time.perf_counter()
            y_pred = model.predict(X_test)
            results.append({
                "algorithm": algorithm,
                "accuracy": float(accuracy_score(y_test, y_pred)),
                "train_time": float(trained - started),
                "pred_time": float((predicted - trained) / 10),
                "peak_memory_kb": None,
                "n_samples": int(len(X)),
                "n_features": int(X.shape[1]),
                "n_train": int(len(X_train)),
                "n_test": int(len(X_test)),
                "random_state": 42,
                "error": None,
            })
        except Exception as exc:
            results.append({
                "algorithm": algorithm, "accuracy": None, "train_time": None,
                "pred_time": None, "peak_memory_kb": None, "n_samples": int(len(X)),
                "n_features": int(X.shape[1]), "n_train": int(len(X_train)),
                "n_test": int(len(X_test)), "random_state": 42,
                "error": f"{type(exc).__name__}: {exc}",
            })
    return results


def run_hyperparameter_comparison(
    X: np.ndarray,
    y: np.ndarray,
    algorithm: str,
    configs: list[dict],
    resolution: int = 40,
) -> dict:
    """Fit the existing estimator on a shared holdout split and measure its surface."""
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 2 or len(X) != len(y) or len(X) < 10:
        raise ValueError("Local hyperparameter comparison requires aligned two-feature data with at least 10 rows.")
    if algorithm not in RACE_CLASSIFIER_NAMES:
        raise ValueError(f"Unknown classification algorithm: {algorithm}")
    if not isinstance(resolution, int) or not 10 <= resolution <= 48:
        raise ValueError("Local hyperparameter comparison grid resolution must be between 10 and 48.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y,
    )
    bounds = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    results = []
    for config in configs:
        model = build_classification_estimator(algorithm, config)
        model.fit(X_train, y_train)
        probabilities = model.predict_proba(grid_points)
        if probabilities.shape[1] == 2:
            surface = probabilities[:, 1].reshape(xx.shape)
            surface_kind = "probability"
        else:
            surface = model.classes_[np.argmax(probabilities, axis=1)].reshape(xx.shape)
            surface_kind = "predicted-class"
        train_accuracy = float(accuracy_score(y_train, model.predict(X_train)))
        test_accuracy = float(accuracy_score(y_test, model.predict(X_test)))
        results.append({
            "config": config,
            "config_label": ", ".join(f"{key}={value}" for key, value in config.items()),
            "grid": np.asarray(surface, dtype=np.float64).tolist(),
            "grid_kind": surface_kind,
            "contour_lines": [],
            "train_accuracy": train_accuracy,
            "test_accuracy": test_accuracy,
            "gap": train_accuracy - test_accuracy,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "random_state": 42,
        })
    return {
        "results": results,
        "grid_bounds": {"x_min": float(bounds[0]), "x_max": float(bounds[1]), "y_min": float(bounds[2]), "y_max": float(bounds[3])},
    }


def iter_classification_race_from_data(
    X: np.ndarray,
    y: np.ndarray,
    algorithms: list[str],
    resolution: int = 80,
):
    """Yield the existing seeded holdout race results for bounded 2D data.

    Fit and prediction timings cover only estimator calls, as in the legacy
    API. They are measurements on the current runtime/device, not portable
    performance claims. Accuracy is from one stratified 80/20 holdout.
    """
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split

    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] != 2 or y.ndim != 1 or len(X) != len(y):
        raise ValueError("Algorithm race requires matching labels and exactly two displayed features.")
    if len(X) < 10 or not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Algorithm race requires at least 10 finite observations.")
    if not 1 <= len(algorithms) <= 10 or len(set(algorithms)) != len(algorithms):
        raise ValueError("Select one to ten distinct algorithms for a comparison race.")
    if any(algorithm not in RACE_CLASSIFIER_NAMES for algorithm in algorithms):
        raise ValueError("One or more selected algorithms are outside the bounded race set.")
    if not isinstance(resolution, int) or not 10 <= resolution <= 150:
        raise ValueError("Algorithm race resolution must be between 10 and 150.")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    bounds = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    bounds_payload = {
        "x_min": float(bounds[0]), "x_max": float(bounds[1]),
        "y_min": float(bounds[2]), "y_max": float(bounds[3]),
    }

    for algorithm in algorithms:
        model = build_classification_estimator(algorithm, {})
        start = time.perf_counter()
        model.fit(X_train, y_train)
        train_time = time.perf_counter() - start
        start = time.perf_counter()
        y_pred = model.predict(X_test)
        pred_time = time.perf_counter() - start
        probabilities = model.predict_proba(grid_points)
        if probabilities.shape[1] == 2:
            grid = probabilities[:, 1].reshape(xx.shape)
            grid_kind = "probability"
        else:
            grid = probabilities.argmax(axis=1).astype(float).reshape(xx.shape)
            grid_kind = "predicted-class"
        yield {
            "algorithm": algorithm,
            "grid": grid.tolist(),
            "grid_kind": grid_kind,
            "class_count": int(np.unique(y).size),
            "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "train_time": round(float(train_time), 4),
            "pred_time": round(float(pred_time), 6),
            "grid_bounds": bounds_payload,
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "random_state": 42,
        }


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
    minimum_resolution: int = 20,
    apply_algorithm_scaling: bool = False,
) -> dict:
    """Run the existing classifier on explicitly mapped CSV data with a 2D view.

    For more than two selected features, standardization and PCA create a
    descriptive two-dimensional projection fitted on all selected rows. This
    visualization does not produce a holdout score.
    """
    from confluence_ml.grid import compute_grid_bounds, generate_meshgrid

    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] < 2 or X.shape[1] > 10 or len(X) < 10 or len(X) > 1_000:
        raise ValueError("Uploaded local classification requires 10 to 1,000 rows and 2 to 10 selected numeric features.")
    class_labels = np.unique(y)
    if (y.ndim != 1 or len(y) != len(X) or len(class_labels) < 2 or len(class_labels) > 10
            or not np.array_equal(class_labels, np.arange(len(class_labels)))):
        raise ValueError("The selected target must contain 2 to 10 classes with contiguous integer codes aligned with the feature rows.")
    if not np.isfinite(X).all() or not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Mapped feature values must be finite and target labels must be integer class codes.")
    if (not isinstance(minimum_resolution, int) or isinstance(minimum_resolution, bool)
            or minimum_resolution not in {10, 20}):
        raise ValueError("Local classification minimum grid resolution must be 10 or 20.")
    if not isinstance(resolution, int) or isinstance(resolution, bool) or not minimum_resolution <= resolution <= 120:
        raise ValueError(f"Local classification grid resolution must be between {minimum_resolution} and 120.")

    params = params if isinstance(params, dict) else {}
    projection_metadata = {
        "original_features": int(X.shape[1]),
        "displayed_dimensions": 2,
        "scaled": True,
        "pca_applied": X.shape[1] > 2,
        "explained_variance_ratio": None,
        "total_variance_explained": None,
    }
    if X.shape[1] == 2:
        if algorithm == "logistic-regression":
            X_display = prepare_logistic_visualization_features(X)
        else:
            from sklearn.preprocessing import StandardScaler
            X_display = StandardScaler().fit_transform(X)
            if apply_algorithm_scaling:
                X_display = StandardScaler().fit_transform(X_display)
    else:
        from sklearn.decomposition import PCA
        from sklearn.preprocessing import StandardScaler
        scaled = StandardScaler().fit_transform(X)
        reducer = PCA(n_components=2, random_state=42)
        X_display = reducer.fit_transform(scaled)
        ratios = [float(value) for value in reducer.explained_variance_ratio_]
        projection_metadata["explained_variance_ratio"] = ratios
        projection_metadata["total_variance_explained"] = float(sum(ratios))

    if algorithm == "logistic-regression":
        fit = fit_logistic_probability_grid
    elif algorithm == "gaussian-nb":
        fit = fit_gaussian_nb_probability_grid
    elif algorithm == "decision-tree":
        fit = fit_decision_tree_probability_grid
    elif algorithm == "knn":
        fit = fit_knn_probability_grid
    elif algorithm == "random-forest":
        fit = fit_random_forest_probability_grid
    elif algorithm in CLASSIFICATION_ALGORITHM_NAMES:
        fit = None
    else:
        raise ValueError(f"Unknown uploaded classification algorithm: {algorithm}")

    bounds = compute_grid_bounds(X_display)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
    if fit is None:
        model = build_classification_estimator(algorithm, params)
        model.fit(X_display, y)
        grid_points = np.column_stack([xx.ravel(), yy.ravel()])
        probabilities = model.predict_proba(grid_points)
        if probabilities.shape[1] == 2:
            grid = probabilities[:, 1].reshape(xx.shape)
        else:
            grid = model.classes_[np.argmax(probabilities, axis=1)].reshape(xx.shape)
    else:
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
        "viz_metadata": projection_metadata,
    }


def run_synthetic_classification_visualization(
    n_samples: int,
    noise: float,
    algorithm: str,
    params: dict | None = None,
    resolution: int = 80,
) -> dict:
    """Run a seeded two-class blobs visualization with a shared classifier.

    The estimator and visualization preprocessing are shared with the mapped
    CSV path. This preserves the legacy two-dimensional scaling conventions
    while allowing the synthetic Run flow to use the extracted 15-model core.
    """
    from confluence_ml.datasets.synthetic import make_blobs_dataset

    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or not 10 <= n_samples <= 1_000:
        raise ValueError("Synthetic local classification requires 10 to 1,000 samples.")
    if not np.isfinite(noise) or noise < 0 or noise > 5:
        raise ValueError("Synthetic local classification noise must be between 0 and 5.")
    if algorithm not in CLASSIFICATION_ALGORITHM_NAMES:
        raise ValueError(f"Unknown synthetic classification algorithm: {algorithm}")
    support_vector = algorithm in {"rbf-svm", "linear-svm", "poly-svm"}
    ensemble = algorithm in {"random-forest", "extra-trees", "adaboost", "gradient-boosting"}
    costly_ensemble = algorithm in {"extra-trees", "adaboost", "gradient-boosting"}
    budget = ((30, 20) if algorithm == "gp-classifier" else (250, 40) if algorithm == "mlp"
              else (400, 60) if support_vector or costly_ensemble else (1_000, 120))
    if n_samples > budget[0] or resolution > budget[1]:
        raise ValueError(f"{algorithm} synthetic local limits are {budget[0]} rows and grid {budget[1]}.")
    values = params if isinstance(params, dict) else {}
    if algorithm == "knn" and n_samples * resolution * resolution * 2 > 15_000_000:
        raise ValueError("KNN synthetic local distance work exceeds the reviewed limit.")
    estimators = int(values.get("n_estimators", 50 if algorithm == "adaboost" else 100))
    if algorithm == "random-forest" and (not 1 <= estimators <= 100 or estimators * resolution * resolution > 1_500_000):
        raise ValueError("Random Forest synthetic local prediction work exceeds the reviewed limit.")
    if ensemble and algorithm != "random-forest" and n_samples * resolution * resolution * estimators > 150_000_000:
        raise ValueError("Synthetic local ensemble prediction work exceeds the reviewed limit.")
    X, y = make_blobs_dataset(n_samples=n_samples, noise=noise, n_classes=2)
    output = run_uploaded_classification_visualization(
        X, y, algorithm, params, resolution, minimum_resolution=10,
        apply_algorithm_scaling=algorithm in SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS,
    )
    output["viz_metadata"]["class_names"] = ["Class 0", "Class 1"]
    return output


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
    if probabilities.shape[1] == 2:
        grid = probabilities[:, 1]
    else:
        # Multiclass surfaces are encoded predicted classes. Preserve the
        # fitted estimator's class ordering rather than probability-column IDs.
        grid = model.classes_[np.argmax(probabilities, axis=1)]
    return np.asarray(grid, dtype=float).reshape(xx.shape), model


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
