"""Measured parameter-sweep frames for the legacy training playground.

Each frame is computed from a fitted scikit-learn estimator. The API streams
these frames for compatibility; the browser worker can return the same frames
for local playback without keeping the API in the compute path.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, log_loss
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier

from confluence_ml.grid import compute_grid_bounds, generate_meshgrid


SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS = frozenset({
    "logistic-regression", "mlp", "decision-tree", "knn",
    "adaboost", "gradient-boosting", "random-forest",
})


def extract_tree_structure(model, feature_names: list[str] | None = None) -> dict:
    """Return a bounded, JSON-compatible view of a fitted sklearn tree."""
    tree = model.tree_
    names = feature_names or [f"Feature {index + 1}" for index in range(model.n_features_in_)]

    def build_node(node_id: int) -> dict:
        left, right = int(tree.children_left[node_id]), int(tree.children_right[node_id])
        value = tree.value[node_id][0]
        common = {
            "id": int(node_id),
            "samples": int(tree.n_node_samples[node_id]),
            "gini": round(float(tree.impurity[node_id]), 4),
        }
        if left == right:
            return {
                **common, "type": "leaf", "prediction": int(np.argmax(value)),
                "class_counts": [int(v) for v in value],
            }
        feature_idx = int(tree.feature[node_id])
        name = names[feature_idx] if feature_idx < len(names) else f"Feature {feature_idx + 1}"
        return {
            **common, "type": "split", "feature": name, "feature_idx": feature_idx,
            "threshold": round(float(tree.threshold[node_id]), 4),
            "left": build_node(left), "right": build_node(right),
        }

    return build_node(0)


def iter_training_playground_frames(
    algorithm: str,
    X: np.ndarray,
    y: np.ndarray,
    params: dict,
    resolution: int = 80,
    feature_names: list[str] | None = None,
) -> Iterator[dict]:
    """Yield actual fitted-estimator states rendered by the legacy lab.

    The estimator families, fixed seed, step values, grid calculation and frame
    fields preserve the existing WebSocket implementation. Inputs are bounded
    by the caller before allocation because each frame contains a dense
    decision surface.
    """
    if algorithm not in SUPPORTED_TRAINING_PLAYGROUND_ALGORITHMS:
        raise ValueError(f"Not available for {algorithm}.")
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    if X.ndim != 2 or y.ndim != 1 or len(X) != len(y) or len(X) < 2 or X.shape[1] != 2:
        raise ValueError("Training playground input must contain matching rows with exactly two displayed features.")
    if not np.isfinite(X).all() or not np.isfinite(y).all():
        raise ValueError("Training playground input must contain only finite values.")
    if not isinstance(resolution, int) or not 10 <= resolution <= 200:
        raise ValueError("Training playback resolution must be between 10 and 200.")

    bounds = compute_grid_bounds(X)
    xx, yy = generate_meshgrid((bounds[0], bounds[1]), (bounds[2], bounds[3]), resolution)
    grid_points = np.column_stack([xx.ravel(), yy.ravel()])
    bounds_payload = {
        "x_min": float(bounds[0]), "x_max": float(bounds[1]),
        "y_min": float(bounds[2]), "y_max": float(bounds[3]),
    }
    class_count = int(np.unique(y).size)
    grid_kind = "probability" if class_count == 2 else "predicted-class"

    def decorate_frame(frame: dict) -> dict:
        frame["grid_kind"] = grid_kind
        frame["class_count"] = class_count
        return frame

    def surface(model) -> np.ndarray:
        probabilities = model.predict_proba(grid_points)
        if probabilities.shape[1] == 2:
            values = probabilities[:, 1]
        else:
            values = probabilities.argmax(axis=1).astype(float)
        return values.reshape(xx.shape)

    if algorithm == "logistic-regression":
        n_epochs = int(params.get("n_epochs", 50))
        model = SGDClassifier(loss="log_loss", random_state=42, warm_start=True)
        losses: list[float] = []
        for epoch in range(1, n_epochs + 1):
            model.fit(X, y)
            grid = surface(model)
            loss = float(log_loss(y, model.predict_proba(X)))
            losses.append(loss)
            coef = model.coef_[0].tolist() if hasattr(model, "coef_") else []
            intercept = float(model.intercept_[0]) if hasattr(model, "intercept_") else 0
            yield decorate_frame({
                "type": "frame", "epoch": epoch, "total_epochs": n_epochs,
                "grid": grid.tolist(), "loss": loss, "loss_history": list(losses),
                "weights": {"coef": [round(float(c), 4) for c in coef], "intercept": round(intercept, 4)},
                "train_accuracy": round(float(accuracy_score(y, model.predict(X))), 4),
                "grid_bounds": bounds_payload,
            })
        return

    if algorithm == "mlp":
        max_epochs = int(params.get("max_epochs", 50))
        hidden_size = int(params.get("hidden_layer_sizes", 50))
        model = MLPClassifier(hidden_layer_sizes=(hidden_size,), max_iter=1, warm_start=True, random_state=42)
        losses = []
        for epoch in range(1, max_epochs + 1):
            model.fit(X, y)
            grid = surface(model)
            loss = float(model.loss_)
            losses.append(loss)
            weight_norms = [round(float(np.linalg.norm(coef)), 4) for coef in model.coefs_]
            yield decorate_frame({
                "type": "frame", "epoch": epoch, "total_epochs": max_epochs,
                "grid": grid.tolist(), "loss": loss, "loss_history": list(losses),
                "weights": {"layer_norms": weight_norms, "n_layers": len(model.coefs_)},
                "train_accuracy": round(float(accuracy_score(y, model.predict(X))), 4),
                "grid_bounds": bounds_payload,
            })
        return

    if algorithm == "decision-tree":
        max_depth = int(params.get("max_depth", 10))
        for depth in range(1, max_depth + 1):
            model = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X, y)
            yield decorate_frame({
                "type": "frame", "depth": depth, "max_depth": max_depth,
                "grid": surface(model).tolist(),
                "tree": extract_tree_structure(model, feature_names),
                "train_accuracy": round(float(accuracy_score(y, model.predict(X))), 4),
                "n_leaves": int(model.get_n_leaves()), "n_nodes": int(model.tree_.node_count),
                "grid_bounds": bounds_payload,
            })
        return

    if algorithm == "knn":
        max_k = int(params.get("max_k", 15))
        if max_k > len(X):
            raise ValueError("K cannot exceed the number of training rows.")
        for k in range(1, max_k + 1):
            model = KNeighborsClassifier(n_neighbors=k).fit(X, y)
            yield decorate_frame({
                "type": "frame", "k": k, "max_k": max_k,
                "grid": surface(model).tolist(),
                "train_accuracy": round(float(accuracy_score(y, model.predict(X))), 4),
                "grid_bounds": bounds_payload,
            })
        return

    n_estimators = int(params.get("n_estimators", 50))
    step = max(1, n_estimators // 25)
    if algorithm == "adaboost":
        model = AdaBoostClassifier(n_estimators=1, random_state=42)
    elif algorithm == "gradient-boosting":
        model = GradientBoostingClassifier(n_estimators=1, random_state=42, warm_start=True)
    else:
        model = RandomForestClassifier(n_estimators=1, random_state=42, warm_start=True)
    accuracy_history: list[float] = []
    for n_trees in range(1, n_estimators + 1, step):
        model.set_params(n_estimators=n_trees)
        model.fit(X, y)
        grid = surface(model)
        accuracy = float(accuracy_score(y, model.predict(X)))
        accuracy_history.append(accuracy)
        yield decorate_frame({
            "type": "frame", "n_trees": n_trees, "total_trees": n_estimators,
            "grid": grid.tolist(), "train_accuracy": round(accuracy, 4),
            "accuracy_history": list(accuracy_history), "grid_bounds": bounds_payload,
        })


def build_training_playground_frames(
    algorithm: str,
    X: np.ndarray,
    y: np.ndarray,
    params: dict,
    resolution: int = 80,
    feature_names: list[str] | None = None,
) -> list[dict]:
    """Materialize the shared frame iterator for callers with batch output."""
    return list(iter_training_playground_frames(algorithm, X, y, params, resolution, feature_names))
