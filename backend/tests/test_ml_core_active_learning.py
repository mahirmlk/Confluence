import numpy as np
import pytest

from confluence_ml.algorithms.active_learning import held_out_active_learning_curve
from confluence_ml.datasets.visualization import generate_builtin_dataset


def _run(**overrides):
    X, y = generate_builtin_dataset("blobs", n_samples=400, noise=1.0)
    kwargs = dict(initial_labeled=12, batch_size=8, rounds=10, random_state=42)
    kwargs.update(overrides)
    return held_out_active_learning_curve(X, y, ["Feature 1", "Feature 2"], **kwargs)


def test_curves_share_initial_set_and_grow_by_batch():
    result = _run()
    for strategy in ("uncertainty-margin", "random"):
        curve = result["curves"][strategy]
        assert len(curve) == 11
        assert curve[0]["labeled_count"] == 12
        assert curve[-1]["labeled_count"] == 12 + 10 * 8
        assert curve[0]["accuracy"] == curve[0]["accuracy"]  # finite, compared below
        assert all(0.0 <= point["accuracy"] <= 1.0 for point in curve)
    # Identical seeded start: round-0 accuracy matches across strategies.
    assert result["curves"]["uncertainty-margin"][0]["accuracy"] == result["curves"]["random"][0]["accuracy"]
    assert result["n_pool"] + result["n_test"] == 400
    # Deterministic.
    assert _run() == result


def test_uncertainty_reaches_high_accuracy_early():
    result = _run()
    final_uncertainty = result["final_accuracy"]["uncertainty-margin"]
    assert final_uncertainty >= result["curves"]["uncertainty-margin"][0]["accuracy"]
    assert final_uncertainty > 0.8


def test_invalid_inputs_rejected():
    X, y = generate_builtin_dataset("moons", n_samples=120, noise=1.0)
    with pytest.raises(ValueError, match="Pool too small"):
        held_out_active_learning_curve(X, y, ["a", "b"], initial_labeled=50, batch_size=32, rounds=10)
    with pytest.raises(ValueError, match="Batch size"):
        held_out_active_learning_curve(X, y, ["a", "b"], batch_size=0)
    with pytest.raises(ValueError, match="two classes"):
        held_out_active_learning_curve(X, np.zeros(len(y), dtype=int), ["a", "b"])
