import numpy as np

from confluence_ml.algorithms.classification import run_classification_benchmark


def test_benchmark_reports_seeded_holdout_and_measured_runtime_without_memory_claim():
    X = np.array([[-2.0, -1.0], [-1.5, -2.0], [-1.0, -1.5], [-0.5, -1.0],
                  [0.5, 1.0], [1.0, 1.5], [1.5, 2.0], [2.0, 1.0],
                  [-2.1, -1.2], [-1.1, -1.8], [1.1, 1.8], [2.1, 1.2]])
    y = np.array([0] * 6 + [1] * 6)

    [result] = run_classification_benchmark(X, y, ["logistic-regression"])

    assert result["random_state"] == 42
    assert result["n_train"] + result["n_test"] == len(X)
    assert result["n_samples"] == len(X)
    assert 0 <= result["accuracy"] <= 1
    assert result["train_time"] >= 0
    assert result["pred_time"] >= 0
    assert result["peak_memory_kb"] is None
    assert result["error"] is None


def test_benchmark_preserves_individual_fit_failures_as_explicit_results():
    X = np.array([[float(i), float(i % 2)] for i in range(12)])
    y = np.array([0] * 6 + [1] * 6)

    [result] = run_classification_benchmark(X, y, ["unknown-model"])

    assert result["accuracy"] is None
    assert result["train_time"] is None
    assert result["error"].startswith("ValueError:")
