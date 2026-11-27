import numpy as np
from skimage.measure import find_contours
from confluence_ml.grid import compute_grid_bounds, generate_meshgrid


def extract_contours(grid: np.ndarray, threshold: float = 0.5) -> list[list[list[float]]]:
    contours = find_contours(grid, level=threshold)
    result = []
    for contour in contours:
        result.append(contour.tolist())
    return result\n