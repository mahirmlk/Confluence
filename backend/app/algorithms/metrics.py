import logging
import numpy as np
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, log_loss,
    r2_score, mean_squared_error, mean_absolute_error
)
from sklearn.model_selection import cross_val_predict, KFold, StratifiedKFold, train_test_split
from sklearn.preprocessing import label_binarize
from ..algorithms.classification import CLASSIFICATION_ALGORITHMS
from ..algorithms.regression import REGRESSION_ALGORITHMS
from ..algorithms.datasets import DATASET_GENERATORS, generate_dataset

logger = logging.getLogger(__name__)


def compute_classification_metrics(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    if dataset_name in DATASET_GENERATORS:
        X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)
        if algorithm_name not in CLASSIFICATION_ALGORITHMS:
            raise ValueError(f"Unknown algorithm: {algorithm_name}")
        from confluence_ml.algorithms.metrics import compute_classification_metrics as shared_classification_metrics

        return shared_classification_metrics(algorithm_name, params, X, y)

    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in CLASSIFICATION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    model = CLASSIFICATION_ALGORITHMS[algorithm_name](params)

    classes, class_counts = np.unique(y, return_counts=True)
    n_splits = min(5, int(class_counts.min()))
    if n_splits < 2:
        raise ValueError("Classification metrics require at least two samples per class for held-out cross-validation")

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    y_probas = cross_val_predict(model, X, y, cv=cv, method="predict_proba")
    y_pred = classes[y_probas.argmax(axis=1)]

    accuracy = float(accuracy_score(y, y_pred))
    precision = float(precision_score(y, y_pred, average="weighted", zero_division=0))
    recall = float(recall_score(y, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y, y_pred, labels=classes).tolist()

    n_classes = len(classes)
    if n_classes == 2:
        fpr, tpr, _ = roc_curve(y, y_probas[:, 1], pos_label=classes[1])
        roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "average": "binary"}
    else:
        # A single micro-averaged curve preserves the existing chart contract.
        # Flatten one-vs-rest targets and scores so every class/sample pair is
        # represented; `roc_curve` itself does not accept multiclass targets.
        y_binary = label_binarize(y, classes=classes)
        fpr, tpr, _ = roc_curve(y_binary.ravel(), y_probas.ravel())
        roc = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "average": "micro"}

    try:
        ll = float(log_loss(y, y_probas, labels=classes))
    except ValueError as e:
        logger.warning("log_loss computation failed: %s", e)
        ll = None

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "confusion_matrix": cm,
        "roc_curve": roc,
        "log_loss": ll,
    }


def compute_regression_metrics(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    if dataset_name in {"sine", "diabetes", "diabetes-full"}:
        from confluence_ml.algorithms.regression import compute_regression_metrics as shared_regression_metrics

        return shared_regression_metrics(
            algorithm_name, params, dataset_name, noise=noise, n_samples=n_samples
        )

    from ..routers.regression import make_sine_dataset, DATASET_GENERATORS_REGRESSION
    if dataset_name in DATASET_GENERATORS_REGRESSION:
        X, y = DATASET_GENERATORS_REGRESSION[dataset_name](n_samples=n_samples, noise=noise)
    else:
        X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in REGRESSION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    model = REGRESSION_ALGORITHMS[algorithm_name](params)

    y_pred = cross_val_predict(
        model, X, y, cv=KFold(n_splits=5, shuffle=True, random_state=42)
    )

    r2 = float(r2_score(y, y_pred))
    mse = float(mean_squared_error(y, y_pred))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y, y_pred))
    residuals = (y - y_pred).tolist()

    return {
        "r2": r2,
        "mse": mse,
        "rmse": rmse,
        "mae": mae,
        "residuals": residuals,
        "predicted": y_pred.tolist(),
        "actual": y.tolist(),
    }


def compute_cross_validation(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    n_folds: int = 5,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in CLASSIFICATION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    from ..grid import extract_contours
    from confluence_ml.algorithms.metrics import compute_classification_cross_validation_from_data
    return compute_classification_cross_validation_from_data(
        algorithm_name, params, X, y, n_folds=n_folds,
        estimator_factory=lambda values: CLASSIFICATION_ALGORITHMS[algorithm_name](values),
        contour_extractor=extract_contours,
    )


def compute_coefficients(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in CLASSIFICATION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    from confluence_ml.algorithms.metrics import compute_classification_coefficients_from_data
    return compute_classification_coefficients_from_data(
        algorithm_name, params, X, y,
        estimator_factory=lambda values: CLASSIFICATION_ALGORITHMS[algorithm_name](values),
    )


def compute_learning_curve(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in CLASSIFICATION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    from confluence_ml.algorithms.metrics import compute_classification_learning_curve_from_data
    return compute_classification_learning_curve_from_data(
        algorithm_name, params, X, y,
        estimator_factory=lambda values: CLASSIFICATION_ALGORITHMS[algorithm_name](values),
    )


def compute_regression_learning_curve(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    from ..routers.regression import DATASET_GENERATORS_REGRESSION
    if dataset_name in DATASET_GENERATORS_REGRESSION:
        X, y = DATASET_GENERATORS_REGRESSION[dataset_name](n_samples=n_samples, noise=noise)
    else:
        X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in REGRESSION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    from confluence_ml.algorithms.regression import compute_regression_learning_curve_from_data
    return compute_regression_learning_curve_from_data(
        algorithm_name, params, X, y,
        estimator_factory=lambda values: REGRESSION_ALGORITHMS[algorithm_name](values),
    )


def compute_regression_cross_validation(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    n_folds: int = 5,
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    from ..routers.regression import DATASET_GENERATORS_REGRESSION
    if dataset_name in DATASET_GENERATORS_REGRESSION:
        X, y = DATASET_GENERATORS_REGRESSION[dataset_name](n_samples=n_samples, noise=noise)
    else:
        X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in REGRESSION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    from confluence_ml.algorithms.regression import compute_regression_cross_validation_from_data
    return compute_regression_cross_validation_from_data(
        algorithm_name, params, X, y, n_folds=n_folds, random_state=42,
        estimator_factory=lambda values: REGRESSION_ALGORITHMS[algorithm_name](values),
    )


def compute_sensitivity(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    param1: str,
    param1_range: list[float],
    param2: str,
    param2_range: list[float],
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in CLASSIFICATION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) < 2 or int(class_counts.min()) < 2:
        raise ValueError("Sensitivity evaluation requires at least two samples per class")

    # Compare every hyperparameter pair on the same deterministic stratified
    # holdout. Scoring the training rows would show resubstitution accuracy,
    # which overstates generalization and makes high-capacity models look
    # artificially strong.
    test_size = max(len(classes), int(np.ceil(len(y) * 0.25)))
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )

    accuracy_grid = []
    error_grid = []
    for v1 in param1_range:
        row = []
        errors = []
        for v2 in param2_range:
            test_params = {**params, param1: v1, param2: v2}
            try:
                model = CLASSIFICATION_ALGORITHMS[algorithm_name](test_params)
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                row.append(float(accuracy_score(y_test, y_pred)))
                errors.append(None)
            except (TypeError, ValueError) as error:
                # A failed candidate is missing evidence, not a zero-score
                # model. Preserve grid shape and expose the bounded reason.
                row.append(None)
                errors.append(f"{type(error).__name__}: {error}"[:200])
        accuracy_grid.append(row)
        error_grid.append(errors)

    return {
        "param1_values": param1_range,
        "param2_values": param2_range,
        "accuracy_grid": accuracy_grid,
        "error_grid": error_grid,
    }


def compute_decision_path(
    algorithm_name: str,
    params: dict,
    dataset_name: str,
    point: list[float],
    noise: float = 0.5,
    n_samples: int = 300,
) -> dict:
    X, y = generate_dataset(dataset_name, n_samples=n_samples, noise=noise)

    if algorithm_name not in CLASSIFICATION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")
    from confluence_ml.algorithms.metrics import compute_decision_path_from_data

    return compute_decision_path_from_data(
        algorithm_name, params, X, y, point,
        estimator_factory=lambda values: CLASSIFICATION_ALGORITHMS[algorithm_name](values),
    )
