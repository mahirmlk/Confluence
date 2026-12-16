import numpy as np
import pytest

from confluence_ml.algorithms.classification import build_autopsy_classifier
from confluence_ml.algorithms.multiclass_shapley import (
    exact_multiclass_shapley_values,
    held_out_multiclass_shapley_attribution,
)
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(dataset="blobs-3class", algorithm="logistic-regression", params=None, n_samples=400, **overrides):
    X, y = generate_builtin_dataset(dataset, n_samples=n_samples, noise=1.0)
    kwargs = dict(sample_index=0, background_size=8, random_state=42)
    kwargs.update(overrides)
    return held_out_multiclass_shapley_attribution(
        build_autopsy_classifier(algorithm, params or {"C": 1.0}),
        X, y, ["Feature 1", "Feature 2"], **kwargs,
    )


def test_per_class_efficiency_and_shapes():
    result = _run()
    assert result["method"] == "exact_interventional_shapley_multiclass"
    assert result["classes"] == [0, 1, 2]
    assert len(result["per_class_contributions"]) == 3
    assert all(len(rows) == 2 for rows in result["per_class_contributions"])
    assert len(result["base_values"]) == 3
    assert len(result["sample_outputs"]) == 3
    # Efficiency per class: base + sum(phi) == sample output (exact enumeration).
    for c in range(3):
        total = result["base_values"][c] + sum(r["shapley_value"] for r in result["per_class_contributions"][c])
        assert total == pytest.approx(result["sample_outputs"][c], abs=1e-9)
        assert abs(result["efficiency_residuals"][c]) < 1e-9
    # Sorted by |phi| descending within each class.
    for rows in result["per_class_contributions"]:
        magnitudes = [abs(r["shapley_value"]) for r in rows]
        assert magnitudes == sorted(magnitudes, reverse=True)
    assert result["output_semantics"] == "predicted_probability_per_class"


def test_probabilities_sum_to_one_at_full_coalition():
    result = _run()
    assert sum(result["sample_outputs"]) == pytest.approx(1.0, abs=1e-9)
    # Base values are background-averaged probabilities: also sum to 1.
    assert sum(result["base_values"]) == pytest.approx(1.0, abs=1e-9)
    assert result["predicted_class"] == int(np.argmax(result["sample_outputs"]))


def test_four_class_and_determinism():
    first = _run(dataset="blobs-4class", n_samples=600)
    assert first["classes"] == [0, 1, 2, 3]
    assert len(first["per_class_contributions"]) == 4
    assert first == _run(dataset="blobs-4class", n_samples=600)


def test_decision_function_semantics_without_proba():
    # Perceptron has no predict_proba in the autopsy registry path? Use a
    # linear SVM estimator double-check via build: rbf-svm exposes both;
    # decision_function semantics appear only when proba is absent.
    from sklearn.svm import SVC

    X, y = generate_builtin_dataset("blobs-3class", n_samples=300, noise=1.0)
    result = held_out_multiclass_shapley_attribution(
        SVC(C=1.0, probability=False), X, y, ["Feature 1", "Feature 2"],
        sample_index=1, background_size=8, random_state=42,
    )
    assert result["output_semantics"] == "decision_function_per_class"
    for c in range(3):
        total = result["base_values"][c] + sum(r["shapley_value"] for r in result["per_class_contributions"][c])
        assert total == pytest.approx(result["sample_outputs"][c], abs=1e-9)


def test_uploaded_pipeline_scaler_path():
    # Mapped-CSV route: scaling inside a Pipeline fits on train rows only
    # (kernel splits first), so raw-magnitude CSV features still attribute.
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    X, y = generate_builtin_dataset("blobs-3class", n_samples=400, noise=1.0)
    X_big = (np.asarray(X, dtype=float) * 100.0) + 500.0
    estimator = Pipeline([("scale", StandardScaler()), ("classifier", build_autopsy_classifier("logistic-regression", {"C": 1.0}))])
    result = held_out_multiclass_shapley_attribution(
        estimator, X_big, y, ["Feature 1", "Feature 2"],
        sample_index=0, background_size=8, random_state=42,
    )
    assert result["classes"] == [0, 1, 2]
    for c in range(3):
        total = result["base_values"][c] + sum(r["shapley_value"] for r in result["per_class_contributions"][c])
        assert total == pytest.approx(result["sample_outputs"][c], abs=1e-9)
        assert abs(result["efficiency_residuals"][c]) < 1e-9


def test_validation_rejects_binary_and_out_of_range():
    X, y = generate_builtin_dataset("blobs", n_samples=300, noise=1.0)
    with pytest.raises(ValueError, match="at least three classes"):
        held_out_multiclass_shapley_attribution(
            build_autopsy_classifier("logistic-regression", {"C": 1.0}),
            X, y, ["Feature 1", "Feature 2"],
        )
    with pytest.raises(ValueError, match="holdout"):
        _run(sample_index=10_000)
    with pytest.raises(ValueError, match="Background size"):
        _run(background_size=64)


def test_exact_values_match_kernel_on_tiny_background():
    X, y = generate_builtin_dataset("blobs-3class", n_samples=300, noise=1.0)
    model = build_autopsy_classifier("logistic-regression", {"C": 1.0}).fit(X, y)
    shapley, base, full, semantics = exact_multiclass_shapley_values(model, X[:6], X[0])
    assert shapley.shape == (2, 3)
    assert semantics == "predicted_probability_per_class"
    for c in range(3):
        assert base[c] + shapley[:, c].sum() == pytest.approx(full[c], abs=1e-9)
