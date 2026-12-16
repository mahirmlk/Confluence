"""Compatibility exports for the extracted seeded dataset generators."""

from __future__ import annotations

import numpy as np
from confluence_ml.datasets.visualization import make_interactive_dataset


def generate_spiral(n_samples: int = 300, noise: float = 0.5, n_classes: int = 2, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return make_interactive_dataset("spiral", n_samples, noise, n_classes)


def generate_xor(n_samples: int = 300, noise: float = 0.15, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return make_interactive_dataset("xor", n_samples, noise)


def generate_gaussian(n_samples: int = 300, noise: float = 0.5, n_classes: int = 2, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return make_interactive_dataset("gaussian", n_samples, noise, n_classes)


def generate_swiss_roll(n_samples: int = 300, noise: float = 0.5, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return make_interactive_dataset("swiss-roll", n_samples, noise)


def generate_circles(n_samples: int = 300, noise: float = 0.05, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return make_interactive_dataset("circles", n_samples, noise)


def generate_moons(n_samples: int = 300, noise: float = 0.1, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return make_interactive_dataset("moons", n_samples, noise)


def generate_linearly_separable(n_samples: int = 300, noise: float = 0.3, **kwargs) -> tuple[np.ndarray, np.ndarray]:
    return make_interactive_dataset("linearly-separable", n_samples, noise)


GENERATORS = {
    "spiral": generate_spiral,
    "xor": generate_xor,
    "gaussian": generate_gaussian,
    "swiss-roll": generate_swiss_roll,
    "circles": generate_circles,
    "moons": generate_moons,
    "linearly-separable": generate_linearly_separable,
}
