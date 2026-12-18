"""Bounded hyperparameter search (single-parameter and grid) with a clean test split."""

from __future__ import annotations

import itertools

import numpy as np
from sklearn.base import clone
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, get_scorer
from sklearn.model_selection import train_test_split


MAX_SAMPLES = 1_000
MAX_FEATURES = 32
MAX_CANDIDATES = 12
MAX_GRID_PARAMS = 3
MAX_GRID_VALUES_PER_PARAM = 8
MAX_GRID_CANDIDATES = 24
SUPPORTED_SCORING = ("accuracy", "balanced_accuracy", "f1_macro")


def _validate_common(estimator, X, y, feature_names, scoring, random_state):
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or not len(X) or not X.shape[1]:
        raise ValueError("X must be a non-empty two-dimensional feature matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one target for each row in X")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric values")
    try:
        y_numeric = y.astype(np.float64)
    except (TypeError, ValueError):
        raise ValueError("y must contain finite numeric class labels") from None
    if not np.isfinite(y_numeric).all():
        raise ValueError("y must contain finite numeric class labels")
    if len(X) > MAX_SAMPLES:
        raise ValueError(f"Hyperparameter search is limited to {MAX_SAMPLES} samples")
    if X.shape[1] > MAX_FEATURES:
        raise ValueError(f"Hyperparameter search is limited to {MAX_FEATURES} features")
    if len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    classes, class_counts = np.unique(y_numeric, return_counts=True)
    if len(classes) < 2:
        raise ValueError("Hyperparameter search requires at least two classes")
    if int(class_counts.min()) < 5:
        raise ValueError("Each class needs at least five samples for train/validation/test splits")
    if scoring not in SUPPORTED_SCORING:
        raise ValueError(f"scoring must be one of {', '.join(SUPPORTED_SCORING)}")
    if not isinstance(random_state, int) or isinstance(random_state, bool) or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2^32-1")
    return X, y_numeric


def _stratified_splits(X, y_numeric, random_state):
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X, y_numeric, test_size=0.2, random_state=random_state, stratify=y_numeric
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val, y_train_val, test_size=0.25, random_state=random_state, stratify=y_train_val
    )
    return X_train, X_val, X_test, y_train.astype(int), y_val.astype(int), y_test.astype(int)


def _validate_values(values, *, label):
    if not isinstance(values, (list, tuple)):
        raise ValueError(f"{label} must be a list of candidate values")
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not np.isfinite(value):
            raise ValueError(f"{label} must all be finite numbers")
    if len(set(values)) != len(values):
        raise ValueError(f"{label} must be distinct")


def _run_trials(estimator, X_train, y_train, X_val, y_val, param_dicts, scoring):
    scorer = get_scorer(scoring)
    trials = []
    best_index = -1
    best_score = -np.inf
    for index, params in enumerate(param_dicts):
        model = clone(estimator)
        model.set_params(**params)
        model.fit(X_train, y_train)
        score = float(scorer(model, X_val, y_val))
        trials.append({
            "index": index,
            "params": {name: float(value) for name, value in params.items()},
            "validation_score": score,
        })
        if score > best_score:
            best_score = score
            best_index = index
    return trials, best_index, float(best_score)


def _refit_test_metrics(estimator, best_params, X_train, y_train, X_val, y_val, X_test, y_test):
    final_model = clone(estimator)
    final_model.set_params(**best_params)
    final_model.fit(
        np.concatenate([X_train, X_val]),
        np.concatenate([y_train, y_val]),
    )
    test_predictions = final_model.predict(X_test)
    return {
        "accuracy": float(accuracy_score(y_test, test_predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_test, test_predictions)),
        "f1_macro": float(f1_score(y_test, test_predictions, average="macro", zero_division=0)),
    }


def held_out_hyperparameter_search(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    param_name: str,
    param_values: list,
    scoring: str = "accuracy",
    random_state: int = 42,
) -> dict:
    """Sweep one hyperparameter on validation, report on untouched test.

    Splits are stratified 60/20/20 (train/validation/test) with one seed
    shared by every trial. Selection uses the validation split only; the
    winning configuration is refit on train+validation and scored once on
    the untouched test split, so the test number is not selection-biased.
    """
    X, y_numeric = _validate_common(estimator, X, y, feature_names, scoring, random_state)
    if not isinstance(param_name, str) or not param_name.strip():
        raise ValueError("param_name must be a non-empty estimator parameter name")
    params = estimator.get_params()
    if param_name not in params:
        raise ValueError(f"Estimator has no parameter {param_name!r}")
    if not isinstance(param_values, (list, tuple)) or not 2 <= len(param_values) <= MAX_CANDIDATES:
        raise ValueError(f"param_values must contain between 2 and {MAX_CANDIDATES} candidates")
    _validate_values(param_values, label="param_values")

    X_train, X_val, X_test, y_train, y_val, y_test = _stratified_splits(X, y_numeric, random_state)
    param_dicts = [{param_name: value} for value in param_values]
    trials, best_index, best_score = _run_trials(
        estimator, X_train, y_train, X_val, y_val, param_dicts, scoring
    )
    for trial, value in zip(trials, param_values):
        trial["value"] = float(value)
    best_value = param_values[best_index]
    test_metrics = _refit_test_metrics(
        estimator, {param_name: best_value},
        X_train, y_train, X_val, y_val, X_test, y_test,
    )

    return {
        "param_name": param_name,
        "param_values": [float(value) for value in param_values],
        "scoring": scoring,
        "trials": trials,
        "best_index": int(best_index),
        "best_value": float(best_value),
        "best_params": {param_name: float(best_value)},
        "best_validation_score": float(best_score),
        "test_metrics_refit": test_metrics,
        "n_train": int(len(X_train)),
        "n_validation": int(len(X_val)),
        "n_test": int(len(X_test)),
        "split": "stratified 60/20/20 train/validation/test with one shared seed; selection on validation only; winner refit on train+validation and scored once on untouched test",
        "random_state": random_state,
        "limitations": [
            "Single-parameter sweep around the current configuration; interactions between hyperparameters are not explored.",
            "One shared split: the validation ranking itself has sampling noise, and the refit test score describes this split and seed only.",
            "The test split was not used for selection, but repeatedly re-running searches against the same test split would eventually leak it.",
        ],
    }


def held_out_grid_search(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    param_grid: dict,
    scoring: str = "accuracy",
    random_state: int = 42,
) -> dict:
    """Sweep a bounded Cartesian grid on validation, report on untouched test.

    Same protocol as :func:`held_out_hyperparameter_search` — stratified
    60/20/20 splits with one shared seed, selection on validation only,
    winner refit on train+validation and scored once on untouched test —
    extended to 2-3 parameters so interactions inside the listed grid are
    explored. Combinations are enumerated deterministically in grid order.
    """
    X, y_numeric = _validate_common(estimator, X, y, feature_names, scoring, random_state)
    if not isinstance(param_grid, dict) or not 2 <= len(param_grid) <= MAX_GRID_PARAMS:
        raise ValueError(f"param_grid must name between 2 and {MAX_GRID_PARAMS} parameters")
    estimator_params = estimator.get_params()
    param_names = list(param_grid.keys())
    for name in param_names:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("param_grid parameter names must be non-empty strings")
        if name not in estimator_params:
            raise ValueError(f"Estimator has no parameter {name!r}")
    combinations = 1
    for name in param_names:
        values = param_grid[name]
        if not isinstance(values, (list, tuple)) or not 2 <= len(values) <= MAX_GRID_VALUES_PER_PARAM:
            raise ValueError(
                f"param_grid[{name!r}] must contain between 2 and {MAX_GRID_VALUES_PER_PARAM} candidates"
            )
        _validate_values(values, label=f"param_grid[{name!r}] values")
        combinations *= len(values)
    if combinations > MAX_GRID_CANDIDATES:
        raise ValueError(f"param_grid expands to {combinations} combinations; the limit is {MAX_GRID_CANDIDATES}")

    X_train, X_val, X_test, y_train, y_val, y_test = _stratified_splits(X, y_numeric, random_state)
    param_dicts = [
        dict(zip(param_names, combo))
        for combo in itertools.product(*(param_grid[name] for name in param_names))
    ]
    trials, best_index, best_score = _run_trials(
        estimator, X_train, y_train, X_val, y_val, param_dicts, scoring
    )
    best_params = trials[best_index]["params"]
    test_metrics = _refit_test_metrics(
        estimator, param_dicts[best_index],
        X_train, y_train, X_val, y_val, X_test, y_test,
    )

    return {
        "param_names": param_names,
        "param_values": {
            name: [float(value) for value in param_grid[name]] for name in param_names
        },
        "scoring": scoring,
        "trials": trials,
        "best_index": int(best_index),
        "best_params": best_params,
        "best_validation_score": float(best_score),
        "test_metrics_refit": test_metrics,
        "n_train": int(len(X_train)),
        "n_validation": int(len(X_val)),
        "n_test": int(len(X_test)),
        "split": "stratified 60/20/20 train/validation/test with one shared seed; selection on validation only; winner refit on train+validation and scored once on untouched test",
        "random_state": random_state,
        "limitations": [
            f"Grid-limited search: only the {combinations} listed combinations are explored; the best region may lie between grid points or outside the listed values.",
            "One shared split: the validation ranking itself has sampling noise, and the refit test score describes this split and seed only.",
            "The test split was not used for selection, but repeatedly re-running searches against the same test split would eventually leak it.",
        ],
    }
