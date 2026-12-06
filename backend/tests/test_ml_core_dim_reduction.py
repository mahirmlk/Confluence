import numpy as np
import pytest

from confluence_ml.algorithms.dim_reduction import DIM_REDUCTION_ALGORITHMS, DIM_REDUCTION_METADATA, fit_and_reduce
from confluence_ml.datasets.visualization import DATASET_GENERATORS, generate_builtin_dataset


def test_dimensionality_reduction_registry_matches_existing_api_algorithms():
    assert DIM_REDUCTION_ALGORITHMS == ["pca", "tsne", "umap", "isomap", "lda"]
    assert [item["name"] for item in DIM_REDUCTION_METADATA] == DIM_REDUCTION_ALGORITHMS
    assert all(set(item) == {"name", "description", "tag"} for item in DIM_REDUCTION_METADATA)


def test_pca_retains_standardized_projection_metadata():
    X = np.array([
        [0.0, 1.0, 3.0], [1.0, 0.0, 2.0], [2.0, 1.0, 0.0],
        [3.0, 2.0, 1.0], [4.0, 3.0, 5.0], [5.0, 4.0, 4.0],
    ])
    embedding, info = fit_and_reduce("pca", {}, X, n_components=2)

    assert embedding.shape == (6, 2)
    assert np.isfinite(embedding).all()
    assert all(0.0 <= value <= 1.0 for value in info["explained_variance"])
    assert sum(info["explained_variance"]) <= 1.0 + 1e-12
    assert np.asarray(info["components"]).shape == (2, 3)


@pytest.mark.parametrize(
    ("algorithm", "params"),
    [
        ("tsne", {"perplexity": 3}),
        ("isomap", {"n_neighbors": 3}),
        ("lda", {}),
    ],
)
def test_manifold_and_supervised_reducers_return_finite_two_dimensional_embeddings(algorithm, params):
    X = np.array([
        [-2.0, -1.0, 0.0], [-1.5, -2.0, 0.5], [-1.0, -1.2, -0.5],
        [1.0, 1.1, 0.0], [1.5, 2.0, -0.5], [2.0, 1.3, 0.5],
        [-2.2, -1.5, 0.3], [-0.8, -1.8, -0.2], [1.2, 1.8, 0.2], [2.2, 1.0, -0.3],
    ])
    y = np.array([0, 0, 0, 1, 1, 1, 0, 0, 1, 1])
    embedding, info = fit_and_reduce(algorithm, params, X, n_components=2, y=y)

    assert embedding.shape == (10, 2)
    assert np.isfinite(embedding).all()
    assert info
    if algorithm == "lda":
        assert np.all(embedding[:, 1] == 0), "two classes yield one LDA component; the legacy API pads the second axis"


def test_unknown_reducer_is_rejected():
    with pytest.raises(ValueError, match="Unknown algorithm"):
        fit_and_reduce("not-a-reducer", {}, np.ones((4, 2)))


def test_shared_visualization_dataset_registry_preserves_all_legacy_builtin_ids():
    assert list(DATASET_GENERATORS) == [
        "blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor",
        "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer",
    ]
    for name in DATASET_GENERATORS:
        X, y = generate_builtin_dataset(name, n_samples=50, noise=0.3)
        repeat_X, repeat_y = generate_builtin_dataset(name, n_samples=50, noise=0.3)
        assert X.ndim == 2 and 1 <= X.shape[1] <= 2
        assert y.ndim == 1 and len(X) == len(y)
        np.testing.assert_array_equal(X, repeat_X)
        np.testing.assert_array_equal(y, repeat_y)
