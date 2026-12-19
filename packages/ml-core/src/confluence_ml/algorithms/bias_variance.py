"""Bootstrap bias-variance decomposition of the Brier score (binary, teaching scope)."""

from __future__ import annotations

import numpy as np
from sklearn.base import clone
from sklearn.model_selection import train_test_split

from confluence_ml.algorithms.hyperparameter_search import _validate_common


MAX_BOOTSTRAPS = 32
MIN_BOOTSTRAPS = 4


def bias_variance_decomposition(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    n_bootstrap: int = 16,
    random_state: int = 42,
) -> dict:
    """Decompose holdout Brier score over bootstrap retrains.

    Protocol: one stratified 80/20 train/test split at ``random_state``.
    The estimator is refit on ``n_bootstrap`` bootstrap resamples of the
    training split (seeded RNG stream). For each test point the spread of
    predicted positive-class probabilities across refits estimates the
    variance term; the squared gap between the refit-mean prediction and
    the observed label estimates the squared-bias term. The residual
    (mean per-refit Brier minus bias^2 minus variance) collects the
    irreducible noise plus finite-bootstrap covariance terms and is
    reported raw, not clamped.
    """
    X, y_numeric = _validate_common(estimator, X, y, feature_names, "accuracy", random_state)
    if not isinstance(n_bootstrap, int) or isinstance(n_bootstrap, bool) or not MIN_BOOTSTRAPS <= n_bootstrap <= MAX_BOOTSTRAPS:
        raise ValueError(f"n_bootstrap must be an integer from {MIN_BOOTSTRAPS} through {MAX_BOOTSTRAPS}")
    classes, class_counts = np.unique(y_numeric, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Bias-variance decomposition supports exactly two classes")
    if int(class_counts.min()) < 10:
        raise ValueError("Each class needs at least ten samples for bootstrap bias-variance decomposition")
    positive_class = float(classes.max())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y_numeric, test_size=0.2, random_state=random_state, stratify=y_numeric
    )
    y_train_int = y_train.astype(int)
    y_test_int = y_test.astype(int)

    rng = np.random.default_rng(random_state)
    predictions = []
    trials = []
    for index in range(n_bootstrap):
        boot_idx = rng.integers(0, len(X_train), size=len(X_train))
        model = clone(estimator)
        model.fit(X_train[boot_idx], y_train_int[boot_idx])
        if not hasattr(model, "predict_proba") or not hasattr(model, "classes_"):
            raise ValueError("Estimator must provide predict_proba after fitting for bias-variance decomposition")
        proba = model.predict_proba(X_test)
        classes_seen = list(model.classes_)
        if positive_class not in classes_seen:
            raise ValueError("A bootstrap refit did not see the positive class; increase the sample size")
        p = proba[:, classes_seen.index(positive_class)].astype(np.float64)
        predictions.append(p)
        trials.append({
            "index": index,
            "test_brier": float(np.mean((p - y_test) ** 2)),
            "train_rows": int(len(boot_idx)),
        })

    stacked = np.vstack(predictions)
    mean_prediction = stacked.mean(axis=0)
    bias2_points = (mean_prediction - y_test) ** 2
    variance_points = stacked.var(axis=0, ddof=1) if n_bootstrap > 1 else np.zeros(len(y_test))
    mean_brier = float(np.mean([t["test_brier"] for t in trials]))
    bias2 = float(np.mean(bias2_points))
    variance = float(np.mean(variance_points))
    residual = mean_brier - bias2 - variance

    return {
        "positive_class": int(positive_class) if float(positive_class).is_integer() else float(positive_class),
        "n_bootstrap": int(n_bootstrap),
        "trials": trials,
        "mean_prediction_brier": float(np.mean((mean_prediction - y_test) ** 2)),
        "mean_refit_brier": mean_brier,
        "bias2": bias2,
        "variance": variance,
        "residual": float(residual),
        "bias2_points": [float(v) for v in bias2_points],
        "variance_points": [float(v) for v in variance_points],
        "mean_prediction": [float(v) for v in mean_prediction],
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "split": "stratified 80/20 train/test at the shared seed; bootstrap resamples of the train split only; test split never refit or selected on",
        "random_state": random_state,
        "limitations": [
            "Binary teaching scope: probabilities are for the positive class and the decomposition uses squared (Brier) loss only.",
            "Bootstrap refits approximate the sampling distribution of the training set; with small training splits the variance term is itself noisy.",
            "The residual mixes irreducible label noise with finite-bootstrap covariance terms and can be slightly negative; it is not a pure noise estimate.",
            "One shared split: values describe this seed and split, not the estimator in general.",
        ],
    }
