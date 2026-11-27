"""Classification operations extracted from the existing backend.

Keep this module narrow: importing the logistic-regression slice must not
import the rest of the estimator registry or server application.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression
from confluence_ml.sanitize import sanitize_params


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
