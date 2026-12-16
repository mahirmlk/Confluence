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


def _make_preprocessor(n_features: int, scaler_name: str, *, include_category: bool = True) -> ColumnTransformer:
    scaler = {
        "standard": StandardScaler,
        "robust": RobustScaler,
        "minmax": MinMaxScaler,
    }[scaler_name]()
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", scaler),
    ])
    transformers = [("numeric", numeric, list(range(n_features)))]
    if include_category:
        categorical = Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("categorical", categorical, [n_features]))
    return ColumnTransformer(
        transformers,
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


def _mapped_python_example(dataset: dict, scaler: str, select_features: int, pca_components: int, classifier: str, hyperparameters: dict, random_state: int) -> str:
    """Export a reproducer that requires the original CSV without embedding its rows."""
    if classifier == "logistic-regression":
        classifier_expression = f"LogisticRegression(C={float(hyperparameters.get('C', 1.0))}, max_iter=1000, random_state={random_state})"
    elif classifier == "decision-tree":
        classifier_expression = f"DecisionTreeClassifier(max_depth={int(hyperparameters.get('max_depth', 5))}, random_state={random_state})"
    else:
        classifier_expression = f"RandomForestClassifier(n_estimators={int(hyperparameters.get('n_estimators', 100))}, random_state={random_state})"
    scaler_expression = {"standard": "StandardScaler()", "robust": "RobustScaler()", "minmax": "MinMaxScaler()"}[scaler]
    pca_line = f'    ("pca", PCA(n_components={pca_components}, random_state={random_state})),\n' if pca_components else ""
    feature_names = repr(dataset["feature_names"])
    class_names = repr(dataset["class_names"])
    return f'''import csv
import hashlib
import re
import numpy as np
from sklearn.decomposition import PCA
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Runtime dependencies for closest numerical reproduction: numpy=={np.__version__}, scikit-learn=={sklearn_version}.
# Select the original local CSV. Its rows are not embedded in this export.
CSV_PATH = "replace-with-original.csv"
EXPECTED_SHA256 = "{dataset['source_sha256']}"
FEATURE_NAMES = {feature_names}
TARGET_NAME = {dataset['target_name']!r}
CLASS_NAMES = {class_names}
RANDOM_STATE = {random_state}
EXPECTED_SOURCE_ROWS = {dataset['source_row_count']}
EXPECTED_INCLUDED_ROWS = {dataset['included_row_count']}
EXPECTED_MISSING_FEATURE_CELLS = {dataset['missing_feature_cell_count']}
EXPECTED_BLANK_TARGET_ROWS = {dataset['excluded_blank_target_count']}
EXPECTED_INVALID_FEATURE_ROWS = {dataset['excluded_invalid_feature_row_count']}

with open(CSV_PATH, "rb") as source:
    source_bytes = source.read()
if hashlib.sha256(source_bytes).hexdigest() != EXPECTED_SHA256:
    raise ValueError("The selected CSV does not match the source used by this run.")
with open(CSV_PATH, "r", encoding="utf-8-sig", newline="") as source:
    reader = csv.DictReader(source)
    if reader.fieldnames is None:
        raise ValueError("The selected CSV does not contain a header.")
    normalized_headers = [name.strip() for name in reader.fieldnames]
    if len(set(normalized_headers)) != len(normalized_headers) or TARGET_NAME not in normalized_headers or any(name not in normalized_headers for name in FEATURE_NAMES):
        raise ValueError("The selected CSV does not contain the recorded mapping.")
    rows = [{{key.strip(): value for key, value in row.items() if key is not None}} for row in reader]
if len(rows) != EXPECTED_SOURCE_ROWS:
    raise ValueError("The selected CSV has a different parsed row count.")

X_rows, y_rows = [], []
blank_target_rows = invalid_feature_rows = missing_feature_cells = 0
# blank numeric cells are retained as np.nan; the median is learned on training rows only.
for row in rows:
    label = (row.get(TARGET_NAME) or "").strip()
    if not label:
        blank_target_rows += 1
        continue
    values = []
    valid_numeric_row = True
    row_missing_cells = 0
    for name in FEATURE_NAMES:
        text = (row.get(name) or "").strip()
        if not text:
            values.append(np.nan)
            row_missing_cells += 1
            continue
        if re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?", text) is None:
            valid_numeric_row = False
            break
        try:
            value = float(text)
        except (TypeError, ValueError):
            valid_numeric_row = False
            break
        if not np.isfinite(value):
            valid_numeric_row = False
            break
        values.append(value)
    if not valid_numeric_row:
        invalid_feature_rows += 1
        continue  # A malformed nonblank numeric cell excludes the whole row.
    if label not in CLASS_NAMES:
        raise ValueError("The selected CSV has a target class not recorded in this run.")
    missing_feature_cells += row_missing_cells
    X_rows.append(values)
    y_rows.append(CLASS_NAMES.index(label))
if len(X_rows) != EXPECTED_INCLUDED_ROWS:
    raise ValueError("The selected CSV does not reproduce the mapped eligible-row count.")
if missing_feature_cells != EXPECTED_MISSING_FEATURE_CELLS or blank_target_rows != EXPECTED_BLANK_TARGET_ROWS or invalid_feature_rows != EXPECTED_INVALID_FEATURE_ROWS:
    raise ValueError("The selected CSV does not reproduce the saved missing-cell and row-exclusion counts.")
X, y = np.asarray(X_rows, dtype=np.float64), np.asarray(y_rows, dtype=np.int64)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
preprocessor = Pipeline([("impute", SimpleImputer(strategy="median", keep_empty_features=True)), ("scale", {scaler_expression})])
steps = [("preprocess", preprocessor), ("select", SelectKBest(f_classif, k={select_features}))]
if {bool(pca_components)!r}:
    steps.append(("pca", PCA(n_components={pca_components}, random_state=RANDOM_STATE)))
steps.append(("classifier", {classifier_expression}))
model = Pipeline(steps)
model.fit(X_train, y_train)  # Every learned transform is fit on training rows only.
prediction = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, prediction))
print("Balanced accuracy:", balanced_accuracy_score(y_test, prediction))
print("Confusion matrix:", confusion_matrix(y_test, prediction, labels=[0, 1]).tolist())
'''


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
    mapped_data: dict | None = None,
) -> dict:
    """Fit an auditable sklearn preprocessing pipeline and held-out model."""
    from confluence_ml.datasets.pipeline import make_pipeline_dataset

    if mapped_data is None:
        if isinstance(n_samples, bool) or not isinstance(n_samples, int) or not 120 <= n_samples <= MAX_SAMPLES:
            raise ValueError("n_samples must be an integer from 120 through 1000")
        if isinstance(n_features, bool) or not isinstance(n_features, int) or not 8 <= n_features <= 64:
            raise ValueError("n_features must be an integer from 8 through 64")
    else:
        if not isinstance(mapped_data, dict):
            raise ValueError("Mapped pipeline data must be a bounded mapping")
        if leakage:
            raise ValueError("Intentional leakage mode is disabled for user-mapped data")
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

    data_lineage = None
    include_category = True
    if mapped_data is None:
        X, y, input_names, numeric_indices = make_pipeline_dataset(
            n_samples=n_samples, n_features=n_features, dataset_kind=dataset_kind,
            random_state=random_state,
        )
    else:
        source_hash = mapped_data.get("source_sha256")
        source_rows = mapped_data.get("source_row_count")
        excluded_rows = mapped_data.get("excluded_row_count")
        target_name = mapped_data.get("target_name")
        feature_names = mapped_data.get("feature_names")
        class_names = mapped_data.get("class_names")
        row_ids = mapped_data.get("row_ids")
        values = mapped_data.get("X")
        labels = mapped_data.get("y")
        excluded_blank_target_count = mapped_data.get("excluded_blank_target_count")
        excluded_invalid_feature_row_count = mapped_data.get("excluded_invalid_feature_row_count")
        if not isinstance(source_hash, str) or len(source_hash) != 64 or any(char not in "0123456789abcdef" for char in source_hash):
            raise ValueError("Mapped pipeline source hash must be a lowercase SHA-256 digest")
        if isinstance(source_rows, bool) or not isinstance(source_rows, int) or not 120 <= source_rows <= 10_000:
            raise ValueError("Mapped pipeline source must contain 120 through 10,000 parsed rows")
        if isinstance(excluded_rows, bool) or not isinstance(excluded_rows, int) or not 0 <= excluded_rows < source_rows:
            raise ValueError("Mapped pipeline excluded-row count is invalid")
        if (isinstance(excluded_blank_target_count, bool) or not isinstance(excluded_blank_target_count, int) or excluded_blank_target_count < 0
            or isinstance(excluded_invalid_feature_row_count, bool) or not isinstance(excluded_invalid_feature_row_count, int) or excluded_invalid_feature_row_count < 0
            or excluded_blank_target_count + excluded_invalid_feature_row_count != excluded_rows):
            raise ValueError("Mapped pipeline exclusion reasons must account for every excluded source row")
        if not isinstance(target_name, str) or not 1 <= len(target_name) <= 128:
            raise ValueError("Mapped pipeline target name is invalid")
        if (not isinstance(feature_names, list) or not 2 <= len(feature_names) <= 10
            or any(not isinstance(name, str) or not 1 <= len(name) <= 128 for name in feature_names)
            or len(set(feature_names)) != len(feature_names) or target_name in feature_names):
            raise ValueError("Mapped pipeline requires 2 through 10 distinct numeric feature names")
        if (not isinstance(class_names, list) or len(class_names) != 2
            or any(not isinstance(name, str) or not 1 <= len(name) <= 128 for name in class_names)
            or len(set(class_names)) != 2):
            raise ValueError("Mapped pipeline supports exactly two distinct non-empty class labels")
        if not isinstance(values, list) or not 120 <= len(values) <= MAX_SAMPLES or not isinstance(labels, list) or len(labels) != len(values):
            raise ValueError("Mapped pipeline requires 120 through 1,000 aligned feature rows and labels")
        if not isinstance(row_ids, list) or len(row_ids) != len(values) or len(set(row_ids)) != len(row_ids):
            raise ValueError("Mapped pipeline requires unique stable source row IDs")
        prefix = source_hash + ":"
        if any(not isinstance(row_id, str) or not row_id.startswith(prefix) or not row_id[len(prefix):].isdigit() for row_id in row_ids):
            raise ValueError("Mapped pipeline row IDs must identify rows in the selected source CSV")
        source_row_indexes = [int(row_id[len(prefix):]) for row_id in row_ids]
        if (any(str(index) != row_id[len(prefix):] or index >= source_rows for index, row_id in zip(source_row_indexes, row_ids, strict=True))
            or len(set(source_row_indexes)) != len(source_row_indexes)):
            raise ValueError("Mapped pipeline row IDs must be canonical, distinct rows inside the selected source CSV")
        if excluded_rows != source_rows - len(values):
            raise ValueError("Mapped pipeline must account for every excluded source row")
        if any(not isinstance(row, list) or len(row) != len(feature_names)
            or any(value is not None and (isinstance(value, bool) or not isinstance(value, (int, float, np.number)) or not np.isfinite(value)) for value in row)
            for row in values):
            raise ValueError("Mapped pipeline features must be rectangular finite numbers or null for blank cells")
        if any(isinstance(label, bool) or not isinstance(label, int) or label not in (0, 1) for label in labels):
            raise ValueError("Mapped pipeline labels must use the binary class IDs 0 and 1")
        if set(labels) != {0, 1} or min(labels.count(0), labels.count(1)) < 4:
            raise ValueError("Mapped pipeline needs both classes with at least four complete target labels each")
        X = np.asarray([[np.nan if value is None else float(value) for value in row] for row in values], dtype=np.float64)
        y = np.asarray(labels, dtype=np.int64)
        input_names = list(feature_names)
        numeric_indices = list(range(len(input_names)))
        n_features = len(input_names)
        n_samples = len(y)
        dataset_kind = "mapped-csv"
        include_category = False
        missing_feature_cell_count = sum(value is None for row in values for value in row)
        declared_missing_feature_cell_count = mapped_data.get("missing_feature_cell_count", missing_feature_cell_count)
        if (isinstance(declared_missing_feature_cell_count, bool) or not isinstance(declared_missing_feature_cell_count, int)
            or declared_missing_feature_cell_count != missing_feature_cell_count):
            raise ValueError("Mapped pipeline missing-cell count does not match the submitted feature matrix")
        data_lineage = {
            "source_sha256": source_hash, "feature_names": input_names, "target_name": target_name,
            "class_names": list(class_names), "source_row_count": source_rows,
            "included_row_count": len(row_ids), "excluded_row_count": excluded_rows,
            "excluded_blank_target_count": excluded_blank_target_count,
            "excluded_invalid_feature_row_count": excluded_invalid_feature_row_count,
            "missing_feature_cell_count": missing_feature_cell_count,
            "row_ids": list(row_ids),
        }
    classes = np.unique(y)
    if len(classes) != 2 or int(np.bincount(y).min()) < 4:
        raise ValueError("Pipeline lesson needs both classes with at least four examples each")
    train_indices, test_indices = train_test_split(
        np.arange(len(y)), test_size=0.25, random_state=random_state, stratify=y
    )
    X_train, X_test = X[train_indices], X[test_indices]
    y_train, y_test = y[train_indices], y[test_indices]
    imputer_fit_X = X if leakage else X_train
    imputer_fit_missing = pd_is_missing(imputer_fit_X)
    all_missing_fit_features = [
        input_names[index] for index in range(len(input_names))
        if imputer_fit_missing[:, index].all()
    ]

    max_encoded_features = n_features + (4 if include_category else 0)
    if select_features > max_encoded_features:
        raise ValueError("select_features exceeds the mapped numeric input width")
    preprocessor = _make_preprocessor(n_features, scaler, include_category=include_category)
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
    holdout_cases = None
    if data_lineage and not leakage:
        predicted_test = np.asarray(model.predict(X_test_model), dtype=np.int64)
        probability_test = np.asarray(model.predict_proba(X_test_model), dtype=np.float64)
        score_indexes = [int(np.flatnonzero(model.classes_ == class_id)[0]) for class_id in (0, 1)]
        holdout_cases = [
            {
                "row_id": data_lineage["row_ids"][int(source_index)],
                "status": "evaluated",
                "expected_class": int(expected),
                "predicted_class": int(predicted),
                "class_scores": [float(probability_test[position, index]) for index in score_indexes],
            }
            for position, (source_index, expected, predicted) in enumerate(zip(test_indices, y_test, predicted_test, strict=True))
        ]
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
        {"id": "dataset", "label": "Mapped CSV rows" if data_lineage else "Mixed tabular data", "status": "measured", "fit_scope": "source hash + explicit mapping" if data_lineage else "generator", "fit_rows": len(y), "input_columns": [], "output_columns": input_names, "output_rows": len(y)},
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
            **({
                "train_row_ids": [data_lineage["row_ids"][int(index)] for index in train_indices],
                "test_row_ids": [data_lineage["row_ids"][int(index)] for index in test_indices],
            } if data_lineage else {}),
        },
        "input_schema": {"feature_names": input_names, "numeric_features": numeric_indices, "categorical_features": [] if not include_category else [n_features], "target_name": data_lineage["target_name"] if data_lineage else "class", "class_names": data_lineage["class_names"] if data_lineage else ["0", "1"], "class_counts": class_counts.astype(int).tolist(), "missing_cells": int(np.sum(pd_is_missing(X))), "all_missing_fit_features": all_missing_fit_features, "all_missing_fit_value": 0.0},
        "nodes": nodes,
        "selected_features": selected_names,
        "model_features": model_names,
        "preprocess_distribution": {"feature": input_names[0], "before": _summary(raw_numeric), "after": _summary(transformed_numeric)},
        "raw_preview_columns": input_names + ([data_lineage["target_name"]] if data_lineage else ["class"]),
        "raw_preview": [row[:-1] + [data_lineage["class_names"][int(row[-1])]] for row in raw_preview] if data_lineage else raw_preview,
        "preprocessed_preview_columns": prepared_names.tolist()[:6],
        "preprocessed_preview": processed_preview,
        "final_preview_columns": model_names[:6],
        "final_preview": final_preview,
        "train_metrics": train_evaluation,
        "test_metrics": test_evaluation,
        "holdout_cases": holdout_cases,
        "evaluation_version": "binary-classification-v1" if holdout_cases is not None else None,
        "holdout_score_order": [0, 1] if holdout_cases is not None else None,
        "holdout_positive_class_id": 1 if holdout_cases is not None else None,
        "leakage_warning": LEAKAGE_WARNING if leakage else None,
        "python_example": _python_example(dataset_kind, n_samples, n_features, scaler, select_features, pca_components, classifier, params, random_state, leakage) if data_lineage is None else _mapped_python_example(data_lineage, scaler, select_features, pca_components, classifier, params, random_state),
        "provenance": {"engine": "shared scikit-learn Pipeline", "seed": int(random_state), "class_order": [int(value) for value in classes], **({"dataset": {key: value for key, value in data_lineage.items() if key != "row_ids"}} if data_lineage else {})},
        "dataset": {key: value for key, value in data_lineage.items() if key != "row_ids"} if data_lineage else None,
        "limitations": [
            "The generated mixed table is a teaching fixture and is not evidence about a real dataset." if data_lineage is None else "The selected CSV was processed locally; raw feature and target rows are not embedded in this result.",
            "The test split is used for one reported comparison; repeatedly selecting settings against it can overfit it.",
            "The null-signal preset intentionally has no predictive relationship; it is used to demonstrate supervised selection leakage.",
            "PCA is fit on the training representation in the proper pipeline and on all rows only in the labeled leakage demonstration.",
        ],
    }


def run_mapped_csv_pipeline_experiment(
    *,
    X: list[list[float | None]],
    y: list[int],
    feature_names: list[str],
    target_name: str,
    class_names: list[str],
    source_sha256: str,
    row_ids: list[str],
    source_row_count: int,
    excluded_row_count: int,
    excluded_blank_target_count: int,
    excluded_invalid_feature_row_count: int,
    missing_feature_cell_count: int | None = None,
    scaler: str = "standard",
    select_features: int = 2,
    pca_components: int = 0,
    classifier: str = "logistic-regression",
    hyperparameters: dict | None = None,
    random_state: int = 42,
) -> dict:
    """Run the reviewed training-only pipeline against bounded mapped CSV rows."""
    return run_pipeline_experiment(
        dataset_kind="signal", n_samples=len(X), n_features=len(feature_names),
        scaler=scaler, select_features=select_features, pca_components=pca_components,
        classifier=classifier, hyperparameters=hyperparameters, leakage=False,
        random_state=random_state,
        mapped_data={
            "X": X, "y": y, "feature_names": feature_names, "target_name": target_name,
            "class_names": class_names, "source_sha256": source_sha256, "row_ids": row_ids,
            "source_row_count": source_row_count, "excluded_row_count": excluded_row_count,
            "excluded_blank_target_count": excluded_blank_target_count,
            "excluded_invalid_feature_row_count": excluded_invalid_feature_row_count,
            **({} if missing_feature_cell_count is None else {"missing_feature_cell_count": missing_feature_cell_count}),
        },
    )


def pd_is_missing(values: np.ndarray) -> np.ndarray:
    """Report missing cells without importing pandas into the local core."""
    return np.asarray([
        [value is None or (isinstance(value, (float, np.floating)) and np.isnan(value)) for value in row]
        for row in values
    ], dtype=bool)
