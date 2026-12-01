"""Measured, leakage-aware preprocessing and classification pipeline runs."""

from __future__ import annotations

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn import __version__ as sklearn_version

from confluence_ml.algorithms.classification import build_autopsy_classifier

MAX_SAMPLES = 1_000
LEAKAGE_WARNING = (
    "Leakage mode fits imputation, encoding, scaling, supervised feature selection, "
    "and optional PCA before the split. Holdout rows and labels influence the "
    "selected representation, so its test metrics are invalid estimates of "
    "generalization. This mode is isolated for teaching only."
)


def _make_preprocessor(n_features: int, scaler_name: str) -> ColumnTransformer:
    scaler = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "minmax": MinMaxScaler,
    }[scaler_name]()
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", scaler),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [
            ("numeric", numeric, list(range(n_features))),
            ("categorical", categorical, [n_features]),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _clean_cell(value):
    if value is None:
        return None
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    return str(value)


def _summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    edges = np.histogram_bin_edges(values, bins=8)
    counts, _ = np.histogram(values, bins=edges)
    return {
        "count": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
        "edges": [float(value) for value in edges],
        "counts": [int(value) for value in counts],
    }


def _metrics(model, X: np.ndarray, y: np.ndarray, classes: np.ndarray) -> dict:
    predicted = np.asarray(model.predict(X))
    probabilities = np.asarray(model.predict_proba(X), dtype=np.float64)
    if probabilities.shape != (len(y), len(classes)) or not np.isfinite(probabilities).all():
        raise ValueError("The fitted pipeline returned invalid class probabilities")
    if np.any(probabilities < 0) or np.any(probabilities > 1) or not np.allclose(probabilities.sum(axis=1), 1.0):
        raise ValueError("Pipeline probability rows must be normalized")
    positive_index = int(np.flatnonzero(model.classes_ == classes[-1])[0])
    positive_probabilities = probabilities[:, positive_index]
    matrix = confusion_matrix(y, predicted, labels=classes)
    return {
        "accuracy": float(accuracy_score(y, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
        "confusion_matrix": matrix.astype(int).tolist(),
        "scores": [
            {"probability": float(score), "is_positive": bool(label == classes[-1])}
            for score, label in zip(positive_probabilities, y, strict=True)
        ],
    }


def _python_example(dataset_kind: str, n_samples: int, n_features: int, scaler: str, select_features: int, pca_components: int, classifier: str, hyperparameters: dict, random_state: int, leakage: bool) -> str:
    if classifier == "logistic-regression":
        classifier_expression = f"LogisticRegression(C={float(hyperparameters.get('C', 1.0))}, max_iter=1000, random_state={random_state})"
    elif classifier == "decision-tree":
        classifier_expression = f"DecisionTreeClassifier(max_depth={int(hyperparameters.get('max_depth', 5))}, random_state={random_state})"
    else:
        classifier_expression = f"RandomForestClassifier(n_estimators={int(hyperparameters.get('n_estimators', 100))}, random_state={random_state})"
    selector_expression = f"SelectKBest(f_classif, k={select_features})"
    pca_expression = f"PCA(n_components={pca_components}, random_state={random_state})"
    pipeline_steps = [
        '("preprocess", preprocessor)',
        f'("select", {selector_expression})',
    ]
    if pca_components:
        pipeline_steps.append(f'("pca", {pca_expression})')
    pipeline_steps.append(f'("classifier", {classifier_expression})')
    steps_text = ",\n    ".join(pipeline_steps)
    imports = """import numpy as np
from sklearn import __version__ as sklearn_version
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
"""
    scaling = {"standard": "StandardScaler()", "robust": "RobustScaler()", "minmax": "MinMaxScaler()"}[scaler]
    code = f'''{imports}
# Recreate the exact seeded synthetic teaching table used in the browser.
# For closest numerical reproduction, use the runtime versions printed below.
# Runtime dependencies: numpy=={np.__version__}, scikit-learn=={sklearn_version}
n_samples = {n_samples}
n_features = {n_features}
random_state = {random_state}
dataset_kind = "{dataset_kind}"
rng = np.random.default_rng(random_state)
numeric_values = rng.normal(size=(n_samples, n_features))
category_codes = rng.integers(0, 4, size=n_samples)
categories = np.asarray(["north", "south", "east", "west"])[category_codes]
if dataset_kind == "signal":
    category_effect = np.choose(category_codes, [-0.5, 0.2, 0.65, -0.1])
    latent = 1.3 * numeric_values[:, 0] - 0.9 * numeric_values[:, 1] + 0.7 * numeric_values[:, 2] + category_effect
    y = (latent + rng.normal(scale=0.9, size=n_samples) > 0).astype(np.int64)
else:
    y = np.tile(np.asarray([0, 1], dtype=np.int64), (n_samples + 1) // 2)[:n_samples]
    rng.shuffle(y)
X = np.empty((n_samples, n_features + 1), dtype=object)
X[:, :n_features] = numeric_values
X[:, n_features] = categories
missing_numeric = rng.random((n_samples, n_features)) < 0.04
X[:, :n_features][missing_numeric] = np.nan
missing_categories = rng.random(n_samples) < 0.04
X[missing_categories, n_features] = np.nan

n_features = X.shape[1] - 1
numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", {scaling})])
categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
preprocessor = ColumnTransformer([
    ("numeric", numeric, list(range(n_features))),
    ("categorical", categorical, [n_features]),
], verbose_feature_names_out=False)
'''
    if leakage:
        code += f'''# INTENTIONAL LEAKAGE: do not use this order in a real evaluation.
X_all = preprocessor.fit_transform(X)
selector = {selector_expression}
X_all = selector.fit_transform(X_all, y)  # sees holdout labels
'''
        if pca_components:
            code += f'''pca = {pca_expression}
X_all = pca.fit_transform(X_all)  # sees holdout feature rows
'''
        code += f'''# This classifier is trained on the training split, after leaked transforms.
X_train, X_test, y_train, y_test = train_test_split(
    X_all, y, test_size=0.25, random_state={random_state}, stratify=y)
model = {classifier_expression}
model.fit(X_train, y_train)
print("Invalid leaked holdout accuracy:", model.score(X_test, y_test))
'''
    else:
        code += f'''pipeline = Pipeline([
    {steps_text}
])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state={random_state}, stratify=y)
pipeline.fit(X_train, y_train)  # every learned transform sees training rows only
print("Train accuracy:", pipeline.score(X_train, y_train))
print("Holdout accuracy:", pipeline.score(X_test, y_test))
'''
    return code


def run_pipeline_experiment(
    *,
    dataset_kind: str = "signal",
    n_samples: int = 320,
    n_features: int = 24,
    scaler: str = "standard",
    select_features: int = 8,
    pca_components: int = 0,
    classifier: str = "logistic-regression",
    hyperparameters: dict | None = None,
    leakage: bool = False,
    random_state: int = 42,
) -> dict:
    """Fit an auditable sklearn preprocessing pipeline and held-out model."""
    from confluence_ml.datasets.pipeline import make_pipeline_dataset

    if isinstance(n_samples, bool) or not isinstance(n_samples, int) or not 120 <= n_samples <= MAX_SAMPLES:
        raise ValueError("n_samples must be an integer from 120 through 1000")
    if isinstance(n_features, bool) or not isinstance(n_features, int) or not 8 <= n_features <= 64:
        raise ValueError("n_features must be an integer from 8 through 64")
    if random_state != 42 or isinstance(random_state, bool):
        raise ValueError("random_state is fixed at 42 for the reviewed pipeline lesson")
    if not isinstance(leakage, bool):
        raise ValueError("leakage must be an explicit boolean")
    if scaler not in {"standard", "robust", "minmax"}:
        raise ValueError("scaler must be standard, robust, or minmax")
    if classifier not in {"logistic-regression", "decision-tree", "random-forest"}:
        raise ValueError("classifier must be logistic-regression, decision-tree, or random-forest")
    if isinstance(select_features, bool) or not isinstance(select_features, int) or not 1 <= select_features <= n_features + 4:
        raise ValueError("select_features must be between 1 and the encoded input width")
    if isinstance(pca_components, bool) or not isinstance(pca_components, int) or not 0 <= pca_components <= select_features:
        raise ValueError("pca_components must be zero (disabled) or no greater than the selected feature count")
    if hyperparameters is not None and not isinstance(hyperparameters, dict):
        raise ValueError("hyperparameters must be a bounded mapping")
    allowed_params = {"logistic-regression": {"C"}, "decision-tree": {"max_depth"}, "random-forest": {"n_estimators"}}[classifier]
    params = hyperparameters or {}
    if set(params) - allowed_params:
        raise ValueError("hyperparameters contain unsupported classifier fields")
    if classifier == "logistic-regression":
        value = params.get("C", 1.0)
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value) or not 0 < value <= 1_000:
            raise ValueError("Logistic Regression C must be finite and between 0 and 1,000")
    elif classifier == "decision-tree":
        value = params.get("max_depth", 5)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 20:
            raise ValueError("Decision Tree max_depth must be an integer from 1 to 20")
    else:
        value = params.get("n_estimators", 100)
        if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= 100:
            raise ValueError("Random Forest n_estimators must be an integer from 1 to 100")

    X, y, input_names, numeric_indices = make_pipeline_dataset(
        n_samples=n_samples, n_features=n_features, dataset_kind=dataset_kind,
        random_state=random_state,
    )
    classes = np.unique(y)
    if len(classes) != 2 or int(np.bincount(y).min()) < 4:
        raise ValueError("Pipeline lesson needs both classes with at least four examples each")
    train_indices, test_indices = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=random_state, stratify=y
    )
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]

    preprocessor = _make_preprocessor(n_features, scaler)
    selector = SelectKBest(score_func=f_classif, k=select_features)
    reducer = PCA(n_components=pca_components, random_state=random_state) if pca_components else "passthrough"
    estimator = build_autopsy_classifier(classifier, params)
    if leakage:
        preprocessor.fit(X, y)
        prepared_all = preprocessor.transform(X)
        prepared_names = np.asarray(preprocessor.get_feature_names_out(input_names))
        selector.fit(prepared_all, y)
        selected_all = selector.transform(prepared_all)
        selected_names = prepared_names[selector.get_support()].tolist()
        if pca_components:
            reducer = PCA(n_components=pca_components, random_state=random_state)
            selected_all = reducer.fit_transform(selected_all)
            model_names = [f"PC{index + 1}" for index in range(pca_components)]
        else:
            model_names = selected_names
        model = Pipeline([("classifier", estimator)])
        model.fit(selected_all[train_indices], y_train)
        X_train_model, X_test_model = selected_all[train_indices], selected_all[test_indices]
        prepared_train = prepared_all[train_indices]
        prepared_test = prepared_all[test_indices]
        selected_train = selected_all[train_indices] if pca_components else selector.transform(prepared_train)
        selected_test = selected_all[test_indices] if pca_components else selector.transform(prepared_test)
        prepared_fit_rows = len(y)
        selector_fit_rows = len(y)
        pca_fit_rows = len(y) if pca_components else 0
        fit_scope = "all rows before split (intentional leakage)"
    else:
        model_steps = [("preprocess", preprocessor), ("select", selector)]
        if pca_components:
            model_steps.append(("pca", reducer))
        model_steps.append(("classifier", estimator))
        model = Pipeline(model_steps)
        model.fit(X_train, y_train)
        prepared_train = model.named_steps["preprocess"].transform(X_train)
        prepared_test = model.named_steps["preprocess"].transform(X_test)
        prepared_names = np.asarray(model.named_steps["preprocess"].get_feature_names_out(input_names))
        selected_train = model.named_steps["select"].transform(prepared_train)
        selected_test = model.named_steps["select"].transform(prepared_test)
        selected_names = prepared_names[model.named_steps["select"].get_support()].tolist()
        if pca_components:
            selected_train = model.named_steps["pca"].transform(selected_train)
            selected_test = model.named_steps["pca"].transform(selected_test)
            model_names = [f"PC{index + 1}" for index in range(pca_components)]
        else:
            model_names = selected_names
        X_train_model, X_test_model = X_train, X_test
        prepared_fit_rows = selector_fit_rows = pca_fit_rows = len(y_train)
        if not pca_components:
            pca_fit_rows = 0
        fit_scope = "training rows only"

    train_evaluation = _metrics(model, X_train_model, y_train, classes)
    test_evaluation = _metrics(model, X_test_model, y_test, classes)
    raw_numeric = np.asarray(X_train[:, 0], dtype=np.float64)
    raw_numeric = raw_numeric[np.isfinite(raw_numeric)]
    transformed_numeric = prepared_train[:, 0]
    class_counts = np.bincount(y, minlength=2)
    preview_count = min(5, len(test_indices))
    raw_preview = [
        [_clean_cell(value) for value in row] + [int(label)]
        for row, label in zip(X_test[:preview_count], y_test[:preview_count], strict=True)
    ]
    processed_preview = [
        [float(value) for value in row[:min(6, row.shape[0])]]
        for row in (model.named_steps["preprocess"].transform(X_test[:preview_count]) if not leakage else prepared_test[:preview_count])
    ]
    selected_preview_values = selected_test[:preview_count]
    final_preview = [[float(value) for value in row[:min(6, row.shape[0])]] for row in selected_preview_values]

    nodes = [
        {"id": "dataset", "label": "Mixed tabular data", "status": "measured", "fit_scope": "generator", "fit_rows": len(y), "input_columns": [], "output_columns": input_names, "output_rows": len(y)},
        {"id": "split", "label": "Stratified split", "status": "measured", "fit_scope": "defined after learned transforms (intentional leakage)" if leakage else "labels only", "fit_rows": 0, "input_columns": input_names, "output_columns": input_names, "output_rows": len(y)},
        {"id": "preprocess", "label": "Impute · scale · encode", "status": "fit", "fit_scope": fit_scope, "fit_rows": prepared_fit_rows, "input_columns": input_names, "output_columns": prepared_names.tolist(), "output_rows": len(y)},
        {"id": "select", "label": "Supervised feature selection", "status": "fit", "fit_scope": fit_scope, "fit_rows": selector_fit_rows, "input_columns": prepared_names.tolist(), "output_columns": selected_names, "output_rows": len(y)},
        {"id": "pca", "label": "PCA", "status": "fit" if pca_components else "disabled", "fit_scope": fit_scope if pca_components else "not applied", "fit_rows": pca_fit_rows, "input_columns": selected_names, "output_columns": model_names if pca_components else selected_names, "output_rows": len(y)},
        {"id": "model", "label": classifier.replace("-", " ").title(), "status": "fit", "fit_scope": "training rows only", "fit_rows": len(y_train), "input_columns": model_names, "output_columns": ["class probability", "predicted class"], "output_rows": len(y_test)},
        {"id": "evaluation", "label": "Held-out evaluation", "status": "measured", "fit_scope": "no fitting", "fit_rows": 0, "input_columns": ["class probability", "predicted class"], "output_columns": ["probability", "observed label"], "output_rows": len(y_test)},
    ]
    if leakage:
        nodes = [nodes[index] for index in (0, 2, 3, 4, 1, 5, 6)]
    return {
        "schema_version": 1,
        "config": {
            "dataset_kind": dataset_kind, "n_samples": int(n_samples), "n_features": int(n_features),
            "scaler": scaler, "select_features": int(select_features), "pca_components": int(pca_components),
            "classifier": classifier, "hyperparameters": params,
            "leakage": bool(leakage), "random_state": int(random_state),
        },
        "split": {
            "strategy": "stratified random holdout", "n_train": int(len(train_indices)),
            "n_test": int(len(test_indices)), "test_fraction": float(len(test_indices) / len(y)),
            "random_state": int(random_state), "train_indices": train_indices[:12].astype(int).tolist(),
            "test_indices": test_indices[:12].astype(int).tolist(),
        },
        "input_schema": {"feature_names": input_names, "numeric_features": numeric_indices, "categorical_features": [n_features], "target_name": "class", "class_counts": class_counts.astype(int).tolist(), "missing_cells": int(np.sum(pd_is_missing(X)))},
        "nodes": nodes,
        "selected_features": selected_names,
        "model_features": model_names,
        "preprocess_distribution": {"feature": input_names[0], "before": _summary(raw_numeric), "after": _summary(transformed_numeric)},
        "raw_preview_columns": input_names + ["class"],
        "raw_preview": raw_preview,
        "preprocessed_preview_columns": prepared_names.tolist()[:6],
        "preprocessed_preview": processed_preview,
        "final_preview_columns": model_names[:6],
        "final_preview": final_preview,
        "train_metrics": train_evaluation,
        "test_metrics": test_evaluation,
        "leakage_warning": LEAKAGE_WARNING if leakage else None,
        "python_example": _python_example(dataset_kind, n_samples, n_features, scaler, select_features, pca_components, classifier, params, random_state, leakage),
        "provenance": {"engine": "shared scikit-learn Pipeline", "seed": int(random_state), "class_order": [int(value) for value in classes]},
        "limitations": [
            "The generated mixed table is a teaching fixture and is not evidence about a real dataset.",
            "The test split is used for one reported comparison; repeatedly selecting settings against it can overfit it.",
            "The null-signal preset intentionally has no predictive relationship; it is used to demonstrate supervised selection leakage.",
            "PCA is fit on the training representation in the proper pipeline and on all rows only in the labeled leakage demonstration.",
        ],
    }


def pd_is_missing(values: np.ndarray) -> np.ndarray:
    """Report missing cells without importing pandas into the local core."""
    return np.asarray([
        [value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)) for value in row]
        for row in values
    ], dtype=bool)
