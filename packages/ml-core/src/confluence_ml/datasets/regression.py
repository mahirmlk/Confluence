"""Seeded synthetic regression data shared by native API and Pyodide."""

import numpy as np
from sklearn.datasets import load_diabetes

REGRESSION_DATASETS = ("sine", "diabetes", "diabetes-full")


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


def make_regression_dataset(dataset_name: str, n_samples: int = 300, noise: float = 0.3):
    """Load an existing built-in regression dataset with its legacy sampling semantics."""
    if dataset_name == "sine":
        return make_sine_regression_dataset(n_samples=n_samples, noise=noise)
    if dataset_name not in {"diabetes", "diabetes-full"}:
        raise ValueError(f"Unsupported shared regression dataset: {dataset_name}.")
    if isinstance(n_samples, (bool, np.bool_)) or not isinstance(n_samples, (int, np.integer)) or not 2 <= n_samples <= 442:
        raise ValueError("The bundled Diabetes datasets require between 2 and 442 samples.")
    if not np.isfinite(noise) or noise < 0 or noise > 5:
        raise ValueError("noise must be finite and between 0 and 5.")
    dataset = load_diabetes(return_X_y=False, scaled=True)
    X = dataset.data[:, [2, 8]] if dataset_name == "diabetes" else dataset.data
    y = dataset.target
    if n_samples < len(X):
        indices = np.random.RandomState(42).choice(len(X), n_samples, replace=False)
        X, y = X[indices], y[indices]
    return np.asarray(X, dtype=float), np.asarray(y, dtype=float)
