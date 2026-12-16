import numpy as np
import pytest
from sklearn.datasets import make_moons

from app.algorithms.explainers.prediction import PredictionExplainer as LegacyPredictionExplainer
from confluence_ml.algorithms.classification import build_classification_estimator
from confluence_ml.algorithms.prediction_explanation import compute_classification_prediction_explanation_from_data


def test_shared_prediction_explanation_matches_existing_explainer():
    X, y = make_moons(n_samples=80, noise=0.12, random_state=42)
    point = np.array([0.2, -0.1])
    model = build_classification_estimator("logistic-regression", {"C": 1.0})
    model.fit(X, y)
    expected = LegacyPredictionExplainer.explain(model, point, ["moon x", "moon y"], X_train=X, y_train=y)

    actual = compute_classification_prediction_explanation_from_data(
        "logistic-regression", {"C": 1.0}, X, y, point, ["moon x", "moon y"]
    )

    assert actual == expected


@pytest.mark.parametrize("bad_point", [[0.0], [float("nan"), 0.0], [float("inf"), 0.0]])
def test_shared_prediction_explanation_rejects_invalid_points(bad_point):
    X, y = make_moons(n_samples=40, noise=0.1, random_state=42)
    with pytest.raises(ValueError, match="point"):
        compute_classification_prediction_explanation_from_data(
            "logistic-regression", {}, X, y, bad_point, ["x", "y"]
        )


def test_shared_prediction_explanation_rejects_unbounded_classifier():
    X, y = make_moons(n_samples=40, noise=0.1, random_state=42)
    with pytest.raises(ValueError, match="bounded classifier"):
        compute_classification_prediction_explanation_from_data(
            "gp-classifier", {}, X, y, [0.0, 0.0], ["x", "y"]
        )
