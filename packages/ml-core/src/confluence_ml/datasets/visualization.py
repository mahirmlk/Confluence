"""Seeded visualization datasets shared by the API and browser worker."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_blobs, make_moons, make_circles, load_iris, load_wine, load_breast_cancer
from sklearn.decomposition import PCA
from confluence_ml.datasets.synthetic import make_blobs_dataset


def make_spirals(n_samples: int = 300, noise: float = 0.5, n_classes: int = 2) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(42)
    counts = [n_samples // n_classes + (c < n_samples % n_classes) for c in range(n_classes)]
    X = np.zeros((n_samples, 2))
    y = np.zeros(n_samples, dtype=int)
    start = 0
    for c in range(n_classes):
        n_per_class = counts[c]
        idx = range(start, start + n_per_class)
        r = np.linspace(0.0, 1, n_per_class)
        t = np.linspace(c * 4, (c + 1) * 4, n_per_class) + rng.randn(n_per_class) * noise * 0.3
        X[idx] = np.column_stack([r * np.sin(t * 2.5), r * np.cos(t * 2.5)])
        y[idx] = c
        start += n_per_class
    return X, y


def make_xor(n_samples: int = 300, noise: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    counts = [n_samples // 4 + (i < n_samples % 4) for i in range(4)]
    rng = np.random.RandomState(42)
    centers = ([1, 1], [-1, -1], [1, -1], [-1, 1])
    X = np.concatenate([
        rng.multivariate_normal(center, [[noise, 0], [0, noise]], count)
        for center, count in zip(centers, counts)
    ])
    y = np.concatenate([np.full(count, i // 2, dtype=int) for i, count in enumerate(counts)])
    return X, y


def make_linearly_separable(n_samples: int = 300, noise: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, 2) * 2
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    X += rng.randn(n_samples, 2) * noise
    return X, y


def make_checkerboard(n_samples: int = 300, noise: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(42)
    X = rng.uniform(-3, 3, (n_samples, 2))
    y = ((np.floor(X[:, 0]).astype(int) + np.floor(X[:, 1]).astype(int)) % 2 == 0).astype(int)
    X += rng.randn(n_samples, 2) * noise
    return X, y


def make_interactive_dataset(generator: str, n_samples: int = 300, noise: float = 0.5, n_classes: int = 2):
    """Run the existing bounded Data Generator Studio definitions locally.

    These formulas and seeds are extracted from ``backend.app.algorithms.generators.core``.
    """
    if not isinstance(n_samples, int) or isinstance(n_samples, bool) or not 10 <= n_samples <= 5_000:
        raise ValueError("Interactive dataset generation requires 10 to 5,000 rows.")
    if not np.isfinite(noise) or not 0 <= noise <= 5:
        raise ValueError("Interactive dataset noise must be between 0 and 5.")
    if not isinstance(n_classes, int) or isinstance(n_classes, bool) or not 2 <= n_classes <= 5:
        raise ValueError("Choose between two and five generated classes.")
    if generator == "spiral":
        return make_spirals(n_samples=n_samples, noise=noise, n_classes=n_classes)
    if generator == "xor":
        return make_xor(n_samples=n_samples, noise=noise)
    if generator == "gaussian":
        return make_blobs(n_samples=n_samples, centers=n_classes, cluster_std=noise, random_state=42)
    if generator == "moons":
        from sklearn.datasets import make_moons
        return make_moons(n_samples=n_samples, noise=noise, random_state=42)
    if generator == "circles":
        from sklearn.datasets import make_circles
        return make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
    if generator == "linearly-separable":
        return make_linearly_separable(n_samples=n_samples, noise=noise)
    if generator == "swiss-roll":
        t = 1.5 * np.pi * (1 + 2 * np.random.RandomState(42).rand(n_samples))
        X = np.column_stack([t * np.cos(t), t * np.sin(t)])
        X += np.random.RandomState(42).randn(*X.shape) * noise
        return X, (t > np.median(t)).astype(int)
    raise ValueError(f"Unknown interactive dataset generator: {generator}")


def _load_two_features(loader, columns: tuple[int, int], n_samples: int, noise: float, noise_scale: str):
    data = loader()
    X = data.data[:, columns]
    y = data.target
    if noise > 0:
        rng = np.random.RandomState(42)
        scale = 0.5 if noise_scale == "absolute" else X.std(axis=0) * 0.3
        X = X + rng.randn(*X.shape) * noise * scale
    if n_samples < len(X):
        idx = np.random.RandomState(42).choice(len(X), n_samples, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def _load_iris_2d(n_samples: int = 300, noise: float = 0.0):
    return _load_two_features(load_iris, (2, 3), n_samples, noise, "absolute")


def _load_wine_2d(n_samples: int = 300, noise: float = 0.0):
    return _load_two_features(load_wine, (0, 12), n_samples, noise, "standard-deviation")


def _load_breast_cancer_2d(n_samples: int = 300, noise: float = 0.0):
    return _load_two_features(load_breast_cancer, (0, 1), n_samples, noise, "standard-deviation")


def reduce_to_2d(X: np.ndarray) -> np.ndarray:
    """Reduce high-dimensional data to 2D using the historical PCA settings."""
    if X.shape[1] <= 2:
        return X
    return PCA(n_components=2, random_state=42).fit_transform(X)


DATASET_GENERATORS = {
    "blobs": lambda n=300, noise=0.5: make_blobs_dataset(n_samples=n, noise=noise, n_classes=2),
    "blobs-3class": lambda n=300, noise=0.5: make_blobs(n_samples=n, centers=3, cluster_std=noise, random_state=42),
    "blobs-4class": lambda n=300, noise=0.5: make_blobs(n_samples=n, centers=4, cluster_std=noise, random_state=42),
    "moons": lambda n=300, noise=0.1: make_moons(n_samples=n, noise=noise, random_state=42),
    "circles": lambda n=300, noise=0.05: make_circles(n_samples=n, noise=noise, factor=0.5, random_state=42),
    "spirals": lambda n=300, noise=0.5: make_spirals(n_samples=n, noise=noise),
    "xor": lambda n=300, noise=0.15: make_xor(n_samples=n, noise=noise),
    "linearly-separable": lambda n=300, noise=0.3: make_linearly_separable(n_samples=n, noise=noise),
    "checkerboard": lambda n=300, noise=0.1: make_checkerboard(n_samples=n, noise=noise),
    "iris": lambda n=300, noise=0.0: _load_iris_2d(n_samples=n, noise=noise),
    "wine": lambda n=300, noise=0.0: _load_wine_2d(n_samples=n, noise=noise),
    "breast-cancer": lambda n=300, noise=0.0: _load_breast_cancer_2d(n_samples=n, noise=noise),
}

BUILTIN_FEATURE_NAMES = {
    "iris": ["petal_length", "petal_width"],
    "wine": ["alcohol", "proline"],
    "breast-cancer": ["radius", "texture"],
}


def generate_builtin_dataset(
    name: str,
    n_samples: int = 300,
    noise: float = 0.5,
    *,
    stratified: bool = False,
    random_state: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one of the existing fixed dataset IDs without backend services.

    ``stratified`` is an opt-in for held-out evaluation on registered datasets:
    it selects a deterministic, class-stratified subset from the canonical
    source rows. Source feature and label values are never modified.
    """
    try:
        if stratified and name in {"iris", "wine", "breast-cancer"}:
            loader, columns = {
                "iris": (load_iris, (2, 3)),
                "wine": (load_wine, (0, 12)),
                "breast-cancer": (load_breast_cancer, (0, 1)),
            }[name]
            data = loader()
            X = data.data[:, columns]
            y = data.target
            if noise > 0:
                rng = np.random.RandomState(42)
                scale = 0.5 if name == "iris" else X.std(axis=0) * 0.3
                X = X + rng.randn(*X.shape) * noise * scale
            if n_samples < len(y):
                from sklearn.model_selection import train_test_split

                selected, _ = train_test_split(
                    np.arange(len(y)),
                    train_size=n_samples,
                    random_state=random_state,
                    stratify=y,
                )
                X, y = X[selected], y[selected]
            return X, y
        return DATASET_GENERATORS[name](n=n_samples, noise=noise)
    except KeyError as exc:
        raise ValueError(f"Unknown built-in dataset: {name}") from exc


def builtin_feature_names(name: str, n_features: int = 2) -> list[str]:
    """Return names matching the exact two-feature built-in generator output."""
    names = BUILTIN_FEATURE_NAMES.get(name)
    if names is None or len(names) != n_features:
        return [f"Feature {index + 1}" for index in range(n_features)]
    return list(names)
