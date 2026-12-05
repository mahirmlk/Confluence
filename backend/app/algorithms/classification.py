import numpy as np
from confluence_ml.algorithms.classification import (
    CLASSIFICATION_ALGORITHM_NAMES,
    build_classification_estimator,
    fit_knn_probability_grid,
    fit_decision_tree_probability_grid,
    fit_random_forest_probability_grid,
    fit_gaussian_nb_probability_grid,
    build_logistic_regression,
    fit_logistic_probability_grid,
)


CLASSIFICATION_ALGORITHMS = {
    name: (lambda params, algorithm=name: build_classification_estimator(algorithm, params))
    for name in CLASSIFICATION_ALGORITHM_NAMES
}


def fit_and_predict_grid(
    algorithm_name: str,
    params: dict,
    X_train: np.ndarray,
    y_train: np.ndarray,
    xx: np.ndarray,
    yy: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if algorithm_name not in CLASSIFICATION_ALGORITHMS:
        raise ValueError(f"Unknown algorithm: {algorithm_name}")

    if algorithm_name == "logistic-regression":
        return fit_logistic_probability_grid(params, X_train, y_train, xx, yy)
    if algorithm_name == "gaussian-nb":
        return fit_gaussian_nb_probability_grid(params, X_train, y_train, xx, yy)
    if algorithm_name == "decision-tree":
        return fit_decision_tree_probability_grid(params, X_train, y_train, xx, yy)
    if algorithm_name == "knn":
        return fit_knn_probability_grid(params, X_train, y_train, xx, yy)
    if algorithm_name == "random-forest":
        return fit_random_forest_probability_grid(params, X_train, y_train, xx, yy)

    model = CLASSIFICATION_ALGORITHMS[algorithm_name](params)
    model.fit(X_train, y_train)

    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    probabilities = model.predict_proba(grid_points)

    if probabilities.shape[1] == 2:
        prob_grid = probabilities[:, 1].reshape(xx.shape)
    else:
        prob_grid = probabilities.argmax(axis=1).astype(float).reshape(xx.shape)

    return prob_grid, model
