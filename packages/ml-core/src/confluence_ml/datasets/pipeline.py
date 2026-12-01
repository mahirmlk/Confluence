"""Seeded mixed-type tabular data for the pipeline engineering lesson."""

from __future__ import annotations

import numpy as np


def make_pipeline_dataset(
    n_samples: int = 320,
    n_features: int = 24,
    *,
    dataset_kind: str = "signal",
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray, list[str], list[int]]:
    """Create a small mixed numeric/categorical classification fixture.

    ``signal`` has a deterministic numeric and categorical decision signal.
    ``null`` uses balanced shuffled labels independent of its input features,
    making it useful for showing how supervised preprocessing can leak test
    labels. Missing values are injected after the target is created.
    """
    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or not 120 <= n_samples <= 1_000:
        raise ValueError("n_samples must be an integer from 120 through 1000")
    if isinstance(n_features, bool) or not isinstance(n_features, int) or not 8 <= n_features <= 64:
        raise ValueError("n_features must be an integer from 8 through 64")
    if dataset_kind not in {"signal", "null"}:
        raise ValueError("dataset_kind must be signal or null")
    if isinstance(random_state, bool) or not isinstance(random_state, int) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2**32-1")

    rng = np.random.default_rng(random_state)
    numeric = rng.normal(size=(n_samples, n_features))
    category_codes = rng.integers(0, 4, size=n_samples)
    categories = np.asarray(["north", "south", "east", "west"])[category_codes]
    if dataset_kind == "signal":
        category_effect = np.choose(category_codes, [-0.5, 0.2, 0.65, -0.1])
        latent = 1.3 * numeric[:, 0] - 0.9 * numeric[:, 1] + 0.7 * numeric[:, 2] + category_effect
        labels = (latent + rng.normal(scale=0.9, size=n_samples) > 0).astype(np.int64)
    else:
        labels = np.tile(np.asarray([0, 1], dtype=np.int64), (n_samples + 1) // 2)[:n_samples]
        rng.shuffle(labels)

    values = np.empty((n_samples, n_features + 1), dtype=object)
    values[:, :n_features] = numeric
    values[:, n_features] = categories
    missing_numeric = rng.random((n_samples, n_features)) < 0.04
    values[:, :n_features][missing_numeric] = np.nan
    missing_categories = rng.random(n_samples) < 0.04
    values[missing_categories, n_features] = np.nan
    names = [f"numeric_{index + 1}" for index in range(n_features)] + ["region"]
    return values, labels, names, list(range(n_features))
