"""Compatibility adapter for the shared visualization dataset generators."""

from __future__ import annotations

import numpy as np
from confluence_ml.datasets.visualization import (
    DATASET_GENERATORS,
    generate_builtin_dataset,
    make_checkerboard,
    make_linearly_separable,
    make_spirals,
    make_xor,
    reduce_to_2d as _reduce_to_2d,
)


def generate_dataset(
    name: str,
    n_samples: int = 300,
    noise: float = 0.5,
    reduce_dim: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep the legacy API behavior while delegating built-ins to ml-core."""
    if name in DATASET_GENERATORS:
        return generate_builtin_dataset(name, n_samples=n_samples, noise=noise)

    from ..datasets.registry import DatasetRegistry
    if not DatasetRegistry.names():
        from ..datasets.loaders import register_all_datasets
        register_all_datasets()

    if DatasetRegistry.exists(name):
        entry = DatasetRegistry.get(name)
        X, y = entry.loader(n_samples=n_samples, noise=noise)
        if reduce_dim and X.shape[1] > 2:
            X = _reduce_to_2d(X)
        return X, y

    raise ValueError(f"Unknown dataset: {name}. Available: {list(DATASET_GENERATORS.keys()) + DatasetRegistry.names()}")


def make_sine_dataset(n_samples: int = 300, noise: float = 0.3):
    from confluence_ml.datasets.regression import make_regression_dataset

    return make_regression_dataset("sine", n_samples=n_samples, noise=noise)


DATASET_GENERATORS_REGRESSION = {
    "sine": make_sine_dataset,
}
