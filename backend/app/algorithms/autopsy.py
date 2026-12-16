"""Compatibility import for the reusable, server-independent ML core."""

from confluence_ml.algorithms.autopsy import (
    _class_probabilities,
    _decision_path,
    _effective_hyperparameters,
    _hypotheses,
    _proposed_test,
    build_failure_autopsy,
)
from confluence_ml.algorithms.classification import build_classification_estimator
from confluence_ml.algorithms.training_errors import build_training_error_autopsy


def build_legacy_training_error_autopsy(algorithm, X, y, feature_names=None, params=None):
    """Preserve the legacy server registry's full model set through shared code."""
    return build_training_error_autopsy(
        algorithm,
        X,
        y,
        feature_names=feature_names,
        params=params,
        estimator_factory=build_classification_estimator,
    )


__all__ = ["build_failure_autopsy", "build_legacy_training_error_autopsy"]
