"""Compatibility import for the reusable, server-independent ML core."""

from confluence_ml.algorithms.autopsy import (
    _class_probabilities,
    _decision_path,
    _effective_hyperparameters,
    _hypotheses,
    _proposed_test,
    build_failure_autopsy,
)

__all__ = ["build_failure_autopsy"]
