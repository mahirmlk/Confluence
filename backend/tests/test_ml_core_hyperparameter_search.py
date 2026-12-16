import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.hyperparameter_search import held_out_hyperparameter_search
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _moons():
    return generate_builtin_dataset("moons", n_samples=240, noise=1.0)


def test_search_selects_validation_argmax_and_reports_untouched_test():
    X, y = _moons()
    result = held_out_hyperparameter_search(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"],
        param_name="C", param_values=[0.01, 0.1, 1.0, 10.0, 100.0], random_state=42,
    )
    assert (result["n_train"], result["n_validation"], result["n_test"]) == (144, 48, 48)
    scores = [trial["validation_score"] for trial in result["trials"]]
    assert result["best_value"] == [0.01, 0.1, 1.0, 10.0, 100.0][result["best_index"]]
    assert result["best_validation_score"] == pytest.approx(max(scores))
    assert result["best_params"] == {"C": result["best_value"]}
    assert set(result["test_metrics_refit"]) == {"accuracy", "balanced_accuracy", "f1_macro"}
    assert all(0.0 <= value <= 1.0 for value in result["test_metrics_refit"].values())
    # Deterministic on the shared seed.
    again = held_out_hyperparameter_search(
        build_autopsy_classifier("logistic-regression", {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"],
        param_name="C", param_values=[0.01, 0.1, 1.0, 10.0, 100.0], random_state=42,
    )
    assert again == result


def test_knn_neighbor_sweep_stays_within_candidates():
    X, y = generate_builtin_dataset("blobs", n_samples=200, noise=1.0)
    result = held_out_hyperparameter_search(
        build_autopsy_classifier("knn", {"n_neighbors": 5}),
        X, y, ["Feature 1", "Feature 2"],
        param_name="n_neighbors", param_values=[1, 5, 11, 21], random_state=42,
    )
    assert result["best_value"] in [1.0, 5.0, 11.0, 21.0]
    assert len(result["trials"]) == 4


def test_rejects_unknown_param_duplicates_and_bad_bounds():
    X, y = _moons()
    estimator = lambda: build_autopsy_classifier("logistic-regression", {"C": 1.0})
    with pytest.raises(ValueError, match="no parameter"):
        held_out_hyperparameter_search(estimator(), X, y, ["a", "b"], param_name="nope", param_values=[1, 2])
    with pytest.raises(ValueError, match="distinct"):
        held_out_hyperparameter_search(estimator(), X, y, ["a", "b"], param_name="C", param_values=[1, 1])
    with pytest.raises(ValueError, match="param_values"):
        held_out_hyperparameter_search(estimator(), X, y, ["a", "b"], param_name="C", param_values=[1])
    with pytest.raises(ValueError, match="param_values"):
        held_out_hyperparameter_search(estimator(), X, y, ["a", "b"], param_name="C", param_values=list(range(13)))
    with pytest.raises(ValueError, match="finite"):
        held_out_hyperparameter_search(estimator(), X, y, ["a", "b"], param_name="C", param_values=[1, float("nan")])
    with pytest.raises(ValueError, match="scoring"):
        held_out_hyperparameter_search(estimator(), X, y, ["a", "b"], param_name="C", param_values=[1, 2], scoring="roc_auc")
