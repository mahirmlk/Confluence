import numpy as np
import pytest
from sklearn.decomposition import PCA

from confluence_ml.algorithms.pca_explorer import explore_pca


def test_explorer_matches_unscaled_full_pca_projection_and_variance():
    X = np.array([
        [1.0, 5.0], [2.0, 4.0], [3.0, 8.0], [4.0, 7.0],
        [5.0, 9.0], [6.0, 8.0], [7.0, 12.0], [8.0, 11.0],
    ])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    expected = PCA().fit_transform(X)

    result = explore_pca(X, y, ["length", "width"], n_components=3)

    np.testing.assert_allclose(result["embedding"], expected, rtol=1e-12, atol=1e-12)
    assert result["n_components"] == 2
    assert result["all_variance"] == pytest.approx(PCA().fit(X).explained_variance_ratio_.round(4).tolist())
    assert result["total_variance_explained"] == pytest.approx(1.0)
    assert result["labels"] == y.tolist()
    assert result["feature_names"] == ["length", "width"]


def test_explorer_returns_sorted_feature_contributions_and_safe_names():
    X = np.array([[0.0, 1.0], [1.0, 2.1], [2.0, 4.0], [3.0, 5.2]])
    result = explore_pca(X, np.array([0, 0, 1, 1]), ["only one name"], n_components=2)

    assert result["feature_names"] == ["Feature 1", "Feature 2"]
    for component in result["feature_contributions"]:
        absolute_loadings = [entry["abs_loading"] for entry in component["contributions"]]
        assert absolute_loadings == sorted(absolute_loadings, reverse=True)
        assert all(entry["abs_loading"] == abs(entry["loading"]) for entry in component["contributions"])


@pytest.mark.parametrize("X,y", [
    (np.ones((8, 2)), np.zeros(8)),
    (np.ones((2, 1)), np.zeros(2)),
    (np.ones((3, 2)), np.zeros(2)),
])
def test_explorer_rejects_non_finite_or_malformed_input(X, y):
    if X.shape == (8, 2):
        X[0, 0] = np.nan
        expected = "finite"
    elif X.shape == (3, 2):
        expected = "one value per row"
    else:
        expected = "at least two rows and two numeric features"
    with pytest.raises(ValueError, match=expected):
        explore_pca(X, y, ["x", "y"])
