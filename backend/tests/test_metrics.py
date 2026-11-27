import numpy as np
import pytest
from app.algorithms import metrics
from app.algorithms.metrics import (
    compute_classification_metrics,
    compute_regression_metrics,
    compute_coefficients,
    compute_learning_curve,
    compute_decision_path,
)
from app.algorithms.datasets import make_spirals, make_xor
from app.algorithms.generators.core import generate_spiral, generate_xor
from app.algorithms.explainers.prediction import PredictionExplainer
from sklearn.tree import DecisionTreeClassifier


def test_classification_metrics_support_multiclass_roc():
    result = compute_classification_metrics(
        "logistic-regression", {}, "blobs-3class", noise=0.5, n_samples=90
    )

    assert result["roc_curve"]["average"] == "micro"
    assert len(result["roc_curve"]["fpr"]) == len(result["roc_curve"]["tpr"])
    assert len(result["confusion_matrix"]) == 3
    assert sum(map(sum, result["confusion_matrix"])) == 90


def test_classification_metrics_do_not_fall_back_to_training_scores(monkeypatch):
    def fail_cross_validation(*args, **kwargs):
        raise ValueError("insufficient class support")

    monkeypatch.setattr(metrics, "cross_val_predict", fail_cross_validation)
    with pytest.raises(ValueError, match="insufficient class support"):
        compute_classification_metrics(
            "logistic-regression", {}, "blobs", n_samples=50
        )


def test_regression_metrics_do_not_fall_back_to_training_scores(monkeypatch):
    def fail_cross_validation(*args, **kwargs):
        raise ValueError("cross-validation unavailable")

    monkeypatch.setattr(metrics, "cross_val_predict", fail_cross_validation)
    with pytest.raises(ValueError, match="cross-validation unavailable"):
        compute_regression_metrics(
            "linear-regression", {}, "sine", n_samples=50
        )


def test_regression_metrics_basic():
    result = compute_regression_metrics("linear-regression", {}, "sine", noise=0.3, n_samples=50)
    assert "r2" in result
    assert "mse" in result
    assert "rmse" in result
    assert "mae" in result
    assert "residuals" in result
    assert "predicted" in result
    assert "actual" in result
    assert len(result["residuals"]) == 50
    assert result["rmse"] >= 0


def test_coefficients_linear():
    result = compute_coefficients("logistic-regression", {"C": 1.0}, "blobs", noise=0.5, n_samples=50)
    assert "coefficients" in result
    assert "intercept" in result
    assert "model_type" in result
    assert result["model_type"] == "linear"
    assert len(result["coefficients"]) > 0


def test_coefficients_tree():
    result = compute_coefficients("random-forest", {"n_estimators": 10}, "blobs", noise=0.5, n_samples=50)
    assert result["model_type"] == "tree"
    assert len(result["coefficients"]) > 0


def test_learning_curve():
    result = compute_learning_curve("logistic-regression", {"C": 1.0}, "blobs", noise=0.5, n_samples=100)
    assert "train_sizes" in result
    assert "train_scores" in result
    assert "validation_scores" in result
    assert len(result["train_sizes"]) == 10
    assert len(result["train_scores"]) == 10


@pytest.mark.parametrize("generator", [make_spirals, generate_spiral])
def test_spiral_generator_preserves_non_divisible_sample_count(generator):
    X, y = generator(n_samples=101, noise=0.2)
    assert X.shape == (101, 2)
    assert y.shape == (101,)
    assert set(np.unique(y)) == {0, 1}
    assert max(np.bincount(y)) - min(np.bincount(y)) <= 1


@pytest.mark.parametrize("generator", [make_xor, generate_xor])
def test_xor_generator_preserves_non_divisible_sample_count(generator):
    X, y = generator(n_samples=101, noise=0.2)
    assert X.shape == (101, 2)
    assert y.shape == (101,)
    assert set(np.unique(y)) == {0, 1}
    assert max(np.bincount(y)) - min(np.bincount(y)) <= 1


def test_learning_curve_stratifies_ordered_spiral_prefixes():
    result = compute_learning_curve(
        "logistic-regression", {}, "spirals", noise=0.2, n_samples=100
    )
    assert result["train_sizes"] == sorted(result["train_sizes"])
    assert all(0 <= score <= 1 for score in result["validation_scores"])


def test_tree_explanation_uses_model_class_labels_and_reconstructs_leaf_counts():
    X = np.array([[0.0], [0.2], [1.0], [1.2]])
    y = np.array([2, 2, 7, 7])
    model = DecisionTreeClassifier(random_state=42).fit(X, y)
    result = PredictionExplainer.explain_tree(model, np.array([0.1]), ["x"])
    leaf = result["path"][-1]
    assert leaf["prediction"] == 2
    assert sum(leaf["class_counts"]) == leaf["samples"]
    assert leaf["confidence"] == 1.0


def test_decision_path_tree():
    result = compute_decision_path("decision-tree", {"max_depth": 5}, "blobs", point=[0.0, 0.0], noise=0.5, n_samples=50)
    assert "path" in result
    assert "prediction" in result
    assert "model_type" in result
    assert result["model_type"] == "tree"
    assert len(result["path"]) > 0


def test_decision_path_linear():
    result = compute_decision_path("logistic-regression", {"C": 1.0}, "blobs", point=[0.0, 0.0], noise=0.5, n_samples=50)
    assert result["model_type"] == "linear"
    assert len(result["path"]) > 0
