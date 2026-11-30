"""Seeded synthetic regression data shared by native API and Pyodide."""

import numpy as np


def make_sine_regression_dataset(n_samples: int = 300, noise: float = 0.3):
    """Reproduce the historical backend sine-cosine generator (seed 42)."""
    if not isinstance(n_samples, (int, np.integer)) or n_samples < 2:
        raise ValueError("n_samples must be an integer of at least 2.")
    if not np.isfinite(noise) or noise < 0 or noise > 5:
        raise ValueError("noise must be finite and between 0 and 5.")
    rng = np.random.RandomState(42)
    X = rng.uniform(-5, 5, (n_samples, 2))
    y = np.sin(X[:, 0]) * np.cos(X[:, 1]) + rng.randn(n_samples) * noise
    return X, y
