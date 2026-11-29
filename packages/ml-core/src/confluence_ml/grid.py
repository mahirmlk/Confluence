"""Small NumPy-only grid helpers extracted from the backend."""

import numpy as np


def generate_meshgrid(
    x_range: tuple[float, float],
    y_range: tuple[float, float],
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    x = np.linspace(x_range[0], x_range[1], resolution)
    y = np.linspace(y_range[0], y_range[1], resolution)
    return np.meshgrid(x, y)


def compute_grid_bounds(
    X: np.ndarray,
    padding_fraction: float = 0.15,
    min_padding: float = 0.5,
) -> tuple[float, float, float, float]:
    x_range = X[:, 0].max() - X[:, 0].min()
    y_range = X[:, 1].max() - X[:, 1].min()
    padding_x = max(x_range * padding_fraction, min_padding)
    padding_y = max(y_range * padding_fraction, min_padding)
    return (
        X[:, 0].min() - padding_x,
        X[:, 0].max() + padding_x,
        X[:, 1].min() - padding_y,
        X[:, 1].max() + padding_y,
    )
