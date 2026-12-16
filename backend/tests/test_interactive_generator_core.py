import numpy as np
import pytest

from app.algorithms.generators.core import GENERATORS
from confluence_ml.datasets.visualization import make_interactive_dataset


@pytest.mark.parametrize("generator", sorted(GENERATORS))
def test_server_compatibility_generator_and_extracted_local_core_are_identical(generator):
    kwargs = {"n_samples": 120, "noise": 0.35, "n_classes": 3}
    legacy = GENERATORS[generator](**kwargs)
    shared = make_interactive_dataset(generator, **kwargs)

    assert np.array_equal(legacy[0], shared[0])
    assert np.array_equal(legacy[1], shared[1])
    assert legacy[0].shape == (120, 2)
    assert np.isfinite(legacy[0]).all()


def test_extracted_generator_retains_server_input_domain():
    X, y = GENERATORS["spiral"](n_samples=5_000, noise=5, n_classes=5)

    assert X.shape == (5_000, 2)
    assert set(np.unique(y)) == {0, 1, 2, 3, 4}
