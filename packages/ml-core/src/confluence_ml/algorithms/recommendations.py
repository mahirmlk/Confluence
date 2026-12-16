"""Transparent dataset-shape heuristics shared by the API and local worker."""

from __future__ import annotations


_DATASET_TIPS = {
    "titanic": ("logistic-regression", "Logistic Regression", "Titanic — sex and class are strong linear predictors"),
    "penguins": ("knn", "K-Nearest Neighbors", "Penguins — bill/flipper measurements cluster well by neighbor proximity"),
    "heart-disease": ("random-forest", "Random Forest", "Heart Disease — mixed feature types benefit from ensemble splits"),
    "adult-income": ("gradient-boosting", "Gradient Boosting", "Adult Income — tabular data with mixed types, boosting excels"),
    "mushroom": ("decision-tree", "Decision Tree", "Mushroom — categorical features with clear decision rules"),
    "wine-quality": ("random-forest", "Random Forest", "Wine Quality — chemical features with non-linear interactions"),
    "iris": ("knn", "K-Nearest Neighbors", "Iris — small, well-separated clusters, KNN is ideal"),
    "wine": ("random-forest", "Random Forest", "Wine — 3 classes with feature interactions"),
    "breast-cancer": ("logistic-regression", "Logistic Regression", "Breast Cancer — linearly separable features"),
    "california-housing": ("random-forest-regressor", "Random Forest Regressor", "Housing — non-linear feature interactions"),
    "california-housing-kaggle": ("gradient-boosting-regressor", "Gradient Boosting Regressor", "Housing — mixed features, boosting handles well"),
    "diabetes": ("ridge", "Ridge Regression", "Diabetes — small dataset, regularization can reduce overfitting"),
    "insurance": ("gradient-boosting-regressor", "Gradient Boosting Regressor", "Insurance — smoker/age interactions need boosting"),
    "concrete": ("random-forest-regressor", "Random Forest Regressor", "Concrete — non-linear curing age relationship"),
    "mall-customers": ("kmeans", "K-Means", "Mall Customers — clear income/spending clusters"),
    "wholesale-customers": ("kmeans", "K-Means", "Wholesale — spending pattern clusters"),
    "seeds": ("agglomerative", "Agglomerative Clustering", "Seeds — hierarchical structure in measurements"),
}


def recommend_algorithms(
    dataset_name: str,
    n_samples: int,
    n_features: int,
    class_counts: list[int],
    *,
    limit: int = 5,
) -> list[dict[str, str | None]]:
    """Return qualitative, deterministic comparison suggestions from measured shape.

    These are rule-of-thumb baselines. They are not fitted, scored, ranked by
    validation accuracy, or probabilities of success.
    """
    if not isinstance(dataset_name, str) or not dataset_name:
        raise ValueError("A dataset name is required for recommendations.")
    if not isinstance(n_samples, int) or n_samples < 1 or not isinstance(n_features, int) or n_features < 1:
        raise ValueError("Dataset dimensions must be positive integers.")
    if not isinstance(limit, int) or not 1 <= limit <= 5:
        raise ValueError("Recommendation limit must be between one and five.")
    if not class_counts or any(not isinstance(count, int) or count < 0 for count in class_counts):
        raise ValueError("Class counts must be non-negative integers.")
    if sum(class_counts) != n_samples:
        raise ValueError("Class counts must sum to the observed sample count.")

    recommendations: list[dict[str, str | None]] = []
    seen: set[str] = set()

    def add(name: str, label: str, reason: str) -> None:
        if name not in seen:
            seen.add(name)
            recommendations.append({"name": name, "label": label, "confidence": None, "reason": reason})

    tip = _DATASET_TIPS.get(dataset_name)
    if tip:
        add(*tip)

    if n_samples < 500:
        add("knn", "K-Nearest Neighbors", "Small dataset — KNN is a simple baseline to compare")
        add("gaussian-nb", "Gaussian Naive Bayes", "Small dataset — Naive Bayes is a lightweight baseline")
    elif n_samples < 2000:
        add("random-forest", "Random Forest", "Medium dataset — an ensemble gives a useful nonlinear comparison")
        add("rbf-svm", "SVM (RBF Kernel)", "Medium dataset — an RBF kernel can model nonlinear boundaries")
    else:
        add("gradient-boosting", "Gradient Boosting", "Large dataset — compare a boosting ensemble under the current runtime budget")
        add("random-forest", "Random Forest", "Large dataset — compare a bagged tree ensemble under the current runtime budget")

    if len(class_counts) > 1:
        minimum, maximum = min(class_counts), max(class_counts)
        class_balance = minimum / maximum if maximum > 0 else 0
        if class_balance < 0.5:
            add("random-forest", "Random Forest", "Class imbalance detected — inspect per-class metrics and thresholds")
    if n_features > 10:
        add("random-forest", "Random Forest", "Many features — compare an ensemble and inspect supported feature importance")
    if sum(count > 0 for count in class_counts) > 2:
        add("gradient-boosting", "Gradient Boosting", "Multiple classes — compare a multiclass-capable estimator")
    return recommendations[:limit]
