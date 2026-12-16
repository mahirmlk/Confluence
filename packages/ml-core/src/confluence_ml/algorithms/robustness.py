"""Bounded held-out covariate- and label-shift diagnostics for toy classifiers."""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

MAX_SAMPLES = 1_000
MAX_SHIFT = 5.0
PSI_PSEUDOCOUNT = 0.5


def _probabilities(estimator, X: np.ndarray, classes: np.ndarray) -> np.ndarray:
    if not hasattr(estimator, "predict_proba"):
        raise ValueError("Robustness diagnostics require an estimator with predict_proba")
    model_classes = np.asarray(estimator.classes_)
    if len(model_classes) != 2 or not np.array_equal(model_classes, classes):
        raise ValueError("The fitted estimator did not retain both expected classes")
    values = np.asarray(estimator.predict_proba(X), dtype=np.float64)
    if values.shape != (len(X), 2) or not np.isfinite(values).all():
        raise ValueError("predict_proba must return finite probabilities for both classes")
    if np.any(values < 0) or np.any(values > 1):
        raise ValueError("predict_proba values must lie between 0 and 1")
    if not np.allclose(values.sum(axis=1), 1.0, rtol=1e-7, atol=1e-9):
        raise ValueError("predict_proba rows must sum to 1")
    positive_index = int(np.flatnonzero(model_classes == classes[1])[0])
    return values[:, positive_index]


def _score_rows(probabilities: np.ndarray, labels: np.ndarray, positive_class) -> list[dict]:
    return [
        {"probability": float(probability), "is_positive": bool(label == positive_class)}
        for probability, label in zip(probabilities, labels, strict=True)
    ]


def _ks_and_wasserstein(baseline_values: np.ndarray, shifted_values: np.ndarray) -> tuple[float, float]:
    """Exact two-sample KS statistic and Wasserstein-1 distance.

    KS = sup_x |F_base(x) - F_shift(x)| over the pooled sample points.
    W1 = integral |F_base - F_shift| dx, computed exactly for the
    empirical distributions by summing |ΔCDF| × segment width over
    consecutive pooled breakpoints (CDFs are constant between points).
    """
    a = np.sort(np.asarray(baseline_values, dtype=np.float64))
    b = np.sort(np.asarray(shifted_values, dtype=np.float64))
    if len(a) == 0 or len(b) == 0:
        raise ValueError("KS/Wasserstein need non-empty baseline and shifted samples")
    points = np.unique(np.concatenate([a, b]))
    cdf_a = np.searchsorted(a, points, side="right") / len(a)
    cdf_b = np.searchsorted(b, points, side="right") / len(b)
    gaps = np.abs(cdf_a - cdf_b)
    ks = float(gaps.max()) if len(gaps) else 0.0
    widths = np.diff(points)
    w1 = float(np.sum(gaps[:-1] * widths)) if len(widths) else 0.0
    return ks, w1


def _feature_shift_summary(
    X_train: np.ndarray,
    X_baseline: np.ndarray,
    X_shifted: np.ndarray,
    feature_names: list[str],
) -> list[dict]:
    summaries = []
    for feature_index, feature_name in enumerate(feature_names):
        # Bin edges come from training features only. Under/over-range samples
        # remain visible as the first/last bins instead of being discarded.
        edges = np.unique(np.quantile(X_train[:, feature_index], np.linspace(0.1, 0.9, 9)))
        baseline_codes = np.searchsorted(edges, X_baseline[:, feature_index], side="right")
        shifted_codes = np.searchsorted(edges, X_shifted[:, feature_index], side="right")
        bins = len(edges) + 1
        baseline_counts = np.bincount(baseline_codes, minlength=bins).astype(np.float64)
        shifted_counts = np.bincount(shifted_codes, minlength=bins).astype(np.float64)
        baseline_share = (baseline_counts + PSI_PSEUDOCOUNT) / (
            baseline_counts.sum() + PSI_PSEUDOCOUNT * bins
        )
        shifted_share = (shifted_counts + PSI_PSEUDOCOUNT) / (
            shifted_counts.sum() + PSI_PSEUDOCOUNT * bins
        )
        psi = float(np.sum((shifted_share - baseline_share) * np.log(shifted_share / baseline_share)))
        ks_statistic, wasserstein1 = _ks_and_wasserstein(
            X_baseline[:, feature_index], X_shifted[:, feature_index]
        )
        train_std = float(np.std(X_train[:, feature_index]))
        summaries.append({
            "feature": feature_name,
            "feature_index": feature_index,
            "training_quantile_edges": [float(edge) for edge in edges],
            "baseline_counts": [int(count) for count in baseline_counts],
            "shifted_counts": [int(count) for count in shifted_counts],
            "psi": psi,
            "ks_statistic": ks_statistic,
            "wasserstein1": wasserstein1,
            "wasserstein1_over_training_std": (
                float(wasserstein1 / train_std) if train_std > 0 else None
            ),
            "pseudocount": PSI_PSEUDOCOUNT,
        })
    return summaries


def held_out_shift_diagnostics(
    estimator,
    X: np.ndarray,
    y: np.ndarray,
    feature_names: list[str],
    *,
    row_ids: list[str] | None = None,
    shift_kind: str = "covariate",
    shift_feature_index: int = 0,
    shift_value: float = 1.0,
    standardized_shift: bool = False,
    positive_prevalence: float = 0.7,
    random_state: int = 42,
) -> dict:
    """Fit on a label-stratified training set and compare a held-out shift.

    Covariate shift adds a bounded constant to one held-out feature while
    retaining labels. With ``standardized_shift=True``, the constant is the
    requested multiple of that feature's standard deviation measured on the
    training rows only. Label shift bootstraps held-out rows by class to a
    requested prevalence, retaining sampled within-class feature values.
    Optional row IDs keep returned score rows traceable to their source rows.
    Neither operation is a claim about a real deployment distribution.
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if X.ndim != 2 or X.shape[1] < 2 or not len(X):
        raise ValueError("X must be a non-empty two-dimensional feature matrix")
    if y.ndim != 1 or len(y) != len(X):
        raise ValueError("y must contain one target for each row in X")
    if not np.issubdtype(y.dtype, np.integer):
        raise ValueError("Shift diagnostics require integer class labels")
    if not np.isfinite(X).all():
        raise ValueError("X must contain only finite numeric values")
    if len(X) < 40 or len(X) > MAX_SAMPLES:
        raise ValueError(f"Shift diagnostics require 40 through {MAX_SAMPLES} samples")
    if not isinstance(feature_names, (list, tuple)) or len(feature_names) != X.shape[1] or any(
        not isinstance(name, str) or not name.strip() for name in feature_names
    ):
        raise ValueError("feature_names must name every feature")
    if row_ids is not None and (
        not isinstance(row_ids, (list, tuple)) or len(row_ids) != len(X)
        or any(not isinstance(row_id, str) or not row_id.strip() for row_id in row_ids)
        or len(set(row_ids)) != len(row_ids)
    ):
        raise ValueError("row_ids must uniquely identify every input row")
    if not isinstance(standardized_shift, bool):
        raise ValueError("standardized_shift must be a boolean")
    if shift_kind not in {"covariate", "label"}:
        raise ValueError("shift_kind must be covariate or label")
    if isinstance(shift_feature_index, bool) or not isinstance(shift_feature_index, int) \
        or not 0 <= shift_feature_index < X.shape[1]:
        raise ValueError("shift_feature_index must select an existing feature")
    if isinstance(shift_value, bool) or not isinstance(shift_value, (int, float)) \
        or not np.isfinite(shift_value) or not -MAX_SHIFT <= shift_value <= MAX_SHIFT:
        raise ValueError(f"shift_value must be finite and between {-MAX_SHIFT} and {MAX_SHIFT}")
    if isinstance(positive_prevalence, bool) or not isinstance(positive_prevalence, (int, float)) \
        or not np.isfinite(positive_prevalence) or not 0.1 <= positive_prevalence <= 0.9:
        raise ValueError("positive_prevalence must be between 0.1 and 0.9")
    if isinstance(random_state, bool) or not isinstance(random_state, int) \
        or not 0 <= random_state <= 2**32 - 1:
        raise ValueError("random_state must be an integer from 0 through 2**32-1")

    classes, class_counts = np.unique(y, return_counts=True)
    if len(classes) != 2:
        raise ValueError("Shift diagnostics currently require exactly two classes")
    if int(class_counts.min()) < 4:
        raise ValueError("Each class needs at least four samples for a stratified holdout")

    train_indices, test_indices = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=random_state, stratify=y
    )
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    estimator.fit(X_train, y_train)
    baseline_probabilities = _probabilities(estimator, X_test, classes)
    baseline_prevalence = float(np.mean(y_test == classes[1]))

    if shift_kind == "covariate":
        shifted_X = X_test.copy()
        shift_scale = float(np.std(X_train[:, shift_feature_index])) if standardized_shift else 1.0
        if not np.isfinite(shift_scale) or (shift_scale <= np.finfo(np.float64).eps and shift_value != 0):
            raise ValueError("The selected training feature has no measurable variation for a standardized shift")
        if shift_scale <= np.finfo(np.float64).eps:
            shift_scale = 0.0
        applied_shift = float(shift_value) * shift_scale
        shifted_X[:, shift_feature_index] += applied_shift
        if not np.isfinite(shifted_X).all():
            raise ValueError("The selected feature perturbation produced non-finite values")
        shifted_y = y_test.copy()
        shifted_source_indices = test_indices
        shifted_probabilities = _probabilities(estimator, shifted_X, classes)
        feature_distributions = _feature_shift_summary(
            X_train, X_test, shifted_X, feature_names
        )
        observed_shifted_prevalence = float(np.mean(shifted_y == classes[1]))
        requested_positive_prevalence = None
    else:
        shift_scale = 1.0
        applied_shift = None
        desired_positive = int(round(len(y_test) * positive_prevalence))
        desired_positive = min(max(desired_positive, 1), len(y_test) - 1)
        counts_by_class = {classes[0]: len(y_test) - desired_positive, classes[1]: desired_positive}
        rng = np.random.default_rng(random_state + 1)
        shifted_indices = np.concatenate([
            rng.choice(np.flatnonzero(y_test == class_value), size=count, replace=True)
            for class_value, count in counts_by_class.items()
        ])
        rng.shuffle(shifted_indices)
        shifted_X, shifted_y = X_test[shifted_indices], y_test[shifted_indices]
        shifted_source_indices = test_indices[shifted_indices]
        shifted_probabilities = _probabilities(estimator, shifted_X, classes)
        feature_distributions = []
        observed_shifted_prevalence = float(np.mean(shifted_y == classes[1]))
        requested_positive_prevalence = float(positive_prevalence)

    positive_class = classes[1]
    return {
        "schema_version": 1,
        "positive_class": int(positive_class),
        "n_train": int(len(y_train)),
        "n_baseline": int(len(y_test)),
        "n_shifted": int(len(shifted_y)),
        "test_fraction": float(len(test_indices) / len(y)),
        "random_state": random_state,
        "shift_kind": shift_kind,
        "shift_feature_index": shift_feature_index,
        "shift_feature": feature_names[shift_feature_index],
        "shift_value": float(shift_value) if shift_kind == "covariate" else None,
        "shift_scale": shift_scale if shift_kind == "covariate" else None,
        "applied_shift": applied_shift,
        "requested_positive_prevalence": requested_positive_prevalence,
        "baseline_positive_prevalence": baseline_prevalence,
        "shifted_positive_prevalence": observed_shifted_prevalence,
        "baseline_scores": _score_rows(baseline_probabilities, y_test, positive_class),
        "shifted_scores": _score_rows(shifted_probabilities, shifted_y, positive_class),
        "baseline_row_ids": [row_ids[index] for index in test_indices] if row_ids is not None else [],
        "shifted_row_ids": [row_ids[index] for index in shifted_source_indices] if row_ids is not None else [],
        "feature_distributions": feature_distributions,
        "limitations": [
            "The model is fit once on the seeded training split; both score sets are measured by that same fitted estimator.",
            "Covariate mode adds a constant only to the selected held-out feature and retains its labels; it is a synthetic perturbation.",
            "Label mode bootstraps held-out rows within each class to change class prevalence; it approximates label shift and includes resampling variability.",
            "Feature PSI uses training-derived quantile bins and a 0.5 pseudocount to keep empty bins finite; no universal PSI threshold is implied.",
            "KS statistic and Wasserstein-1 are exact two-sample distances between the baseline and shifted holdout feature values (covariate mode only); they describe distribution change magnitude, not a universal drift alarm threshold.",
            "A distribution change alone does not establish performance degradation, and a performance change does not identify its cause.",
            "Repeatedly selecting settings based on this one holdout can overfit; confirm conclusions on a separate deployment sample.",
        ],
    }
