import numpy as np
from sklearn.datasets import make_blobs, make_moons, make_circles


def generate_spiral(n_samples: int = 300, noise: float = 0.5, n_classes: int = 2, **kwargs) -> tuple[np.ndarray, np.ndarray]:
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


def generate_xor(n_samples: int = 300, noise: float = 0.15, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    counts = [n_samples // 4 + (i < n_samples % 4) for i in range(4)]
    rng = np.random.RandomState(42)
    centers = ([1, 1], [-1, -1], [1, -1], [-1, 1])
    X = np.concatenate([
        rng.multivariate_normal(center, [[noise, 0], [0, noise]], count)
        for center, count in zip(centers, counts)
    ])
    y = np.concatenate([np.full(count, i // 2, dtype=int) for i, count in enumerate(counts)])
    return X, y


def generate_gaussian(n_samples: int = 300, noise: float = 0.5, n_classes: int = 2, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_blobs(n_samples=n_samples, centers=n_classes, cluster_std=noise, random_state=42)
    return X, y


def generate_swiss_roll(n_samples: int = 300, noise: float = 0.5, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    t = 1.5 * np.pi * (1 + 2 * np.random.RandomState(42).rand(n_samples))
    x = t * np.cos(t)
    z = t * np.sin(t)
    y_continuous = t
    y = (y_continuous > np.median(y_continuous)).astype(int)
    X = np.column_stack([x, z])
    X += np.random.RandomState(42).randn(*X.shape) * noise
    return X, y


def generate_circles(n_samples: int = 300, noise: float = 0.05, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_circles(n_samples=n_samples, noise=noise, factor=0.5, random_state=42)
    return X, y


def generate_moons(n_samples: int = 300, noise: float = 0.1, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    X, y = make_moons(n_samples=n_samples, noise=noise, random_state=42)
    return X, y


def generate_linearly_separable(n_samples: int = 300, noise: float = 0.3, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.RandomState(42)
    X = rng.randn(n_samples, 2) * 2
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    X += rng.randn(n_samples, 2) * noise
    return X, y


GENERATORS = {
    "spiral": generate_spiral,
    "xor": generate_xor,
    "gaussian": generate_gaussian,
    "swiss-roll": generate_swiss_roll,
    "circles": generate_circles,
    "moons": generate_moons,
    "linearly-separable": generate_linearly_separable,
}
