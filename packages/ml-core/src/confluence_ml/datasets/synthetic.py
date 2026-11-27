"""Deterministic synthetic datasets reused from the existing backend."""

from sklearn.datasets import make_blobs


def make_blobs_dataset(
    n_samples: int = 300,
    noise: float = 0.5,
    n_classes: int = 2,
):
    """Return the existing seeded Gaussian blobs dataset.

    This preserves the historical ``make_blobs`` behavior and seed used by
    ``backend.app.algorithms.datasets.DATASET_GENERATORS``.
    """
    return make_blobs(
        n_samples=n_samples,
        centers=n_classes,
        cluster_std=noise,
        random_state=42,
    )
