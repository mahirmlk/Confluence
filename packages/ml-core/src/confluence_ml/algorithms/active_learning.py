"""Bounded pool-based active-learning curves (uncertainty vs random).

A fixed stratified holdout is never queried. From the remaining pool both
strategies start from the identical seeded initial labeled set, then add
batches of the same size: uncertainty sampling picks the points closest to
the decision boundary (|p - 0.5| smallest under a logistic model refit
each round); random sampling picks uniformly. Curves report holdout
accuracy against labeled count so query-efficiency claims stay measured,
not asserted.
"""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MAX_SAMPLES = 2_000
MAX_FEATURES = 32
STRATEGIES = ("uncertainty-margin", "random")


def _validate_bounded(name, value, low, high, integer=True):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    if integer and not float(value).is_integer():
        raise ValueError(f"{name} must be an integer")
    if not low <= float(value) <= high:
        raise ValueError(f"{name} must be between {low} and {high}")
    return int(value)


def _fit_and_score(X_labeled, y_labeled, X_test, y_test):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(X_labeled, y_labeled)
    accuracy = float(model.score(X_test, y_test))
    return model, accuracy


def held_out_active_learning_curve(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    initial_labeled: int = 12,
    batch_size: int = 8,
    rounds: int = 10,
    random_state: int = 42,
) -> dict:
    initial_labeled = _validate_bounded("Initial labeled count", initial_labeled, 4, 100)
    batch_size = _validate_bounded("Batch size", batch_size, 1, 64)
    rounds = _validate_bounded("Rounds", rounds, 1, 25)
    X = np.asarray(X, dtype=float)
    y = np.asarray(y).astype(int).ravel()
    if X.ndim != 2 or X.shape[0] != len(y) or X.shape[0] < 80 or X.shape[0] > MAX_SAMPLES or X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Active learning needs 80-{MAX_SAMPLES} rows matching y and at most {MAX_FEATURES} features")
    if not np.all(np.isfinite(X)) or len(np.unique(y)) != 2:
        raise ValueError("Active learning needs finite features and exactly two classes")
    if len(feature_names) != X.shape[1]:
        raise ValueError("Feature names must match the feature matrix width")
    needed = initial_labeled + batch_size * rounds
    # Holdout is 25% of rows; the pool must cover every query.
    if needed > int(0.75 * X.shape[0]) - 8:
        raise ValueError(
            f"Pool too small: initial {initial_labeled} + {rounds} rounds x batch {batch_size} exceeds the 75% pool. "
            "Reduce rounds/batch or increase samples."
        )

    X_pool, X_test, y_pool, y_test = train_test_split(
        X, y, test_size=0.25, random_state=random_state, stratify=y
    )
    rng = np.random.default_rng(random_state)
    initial_idx = rng.choice(len(X_pool), size=initial_labeled, replace=False)

    curves = {}
    for strategy in STRATEGIES:
        labeled = list(initial_idx)
        unlabeled = [i for i in range(len(X_pool)) if i not in set(initial_idx.tolist())]
        strategy_rng = np.random.default_rng(random_state + (1 if strategy == "random" else 2))
        points = []
        model, accuracy = _fit_and_score(X_pool[labeled], y_pool[labeled], X_test, y_test)
        points.append({"round": 0, "labeled_count": len(labeled), "accuracy": accuracy})
        for round_index in range(1, rounds + 1):
            if strategy == "uncertainty-margin":
                probs = model.predict_proba(X_pool[unlabeled])[:, 1]
                order = np.argsort(np.abs(probs - 0.5))
                chosen_positions = order[:batch_size]
            else:
                chosen_positions = strategy_rng.choice(len(unlabeled), size=batch_size, replace=False)
            chosen = [unlabeled[int(pos)] for pos in chosen_positions]
            labeled.extend(chosen)
            chosen_set = set(chosen)
            unlabeled = [i for i in unlabeled if i not in chosen_set]
            model, accuracy = _fit_and_score(X_pool[labeled], y_pool[labeled], X_test, y_test)
            points.append({"round": round_index, "labeled_count": len(labeled), "accuracy": accuracy})
        curves[strategy] = points

    return {
        "strategies": list(STRATEGIES),
        "curves": curves,
        "initial_labeled": initial_labeled,
        "batch_size": batch_size,
        "rounds": rounds,
        "n_pool": int(len(X_pool)),
        "n_test": int(len(X_test)),
        "final_accuracy": {
            strategy: curves[strategy][-1]["accuracy"] for strategy in STRATEGIES
        },
        "score_semantics": (
            "Holdout accuracy (fixed stratified 25% test split, never queried) vs labeled count. "
            "Both strategies share the same seeded initial labeled set and batch size; "
            "uncertainty = smallest |p-0.5| under a refit logistic model, random = uniform pool draw."
        ),
        "feature_names": list(feature_names),
    }
