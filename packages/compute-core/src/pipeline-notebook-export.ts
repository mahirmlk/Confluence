import type { RunArtifactEnvelope } from "@confluence/schemas/run-artifact-envelope";

type RecordValue = Record<string, unknown>;

function isRecord(value: unknown): value is RecordValue {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}

function pythonString(value: string): string {
  // JSON strings are valid Python string literals and keep user column names inert.
  return JSON.stringify(value);
}

function trustedVersion(value: unknown): string | null {
  if (typeof value !== "string") return null;
  // Only a conservative numeric PEP 440 subset may enter a copyable pip command.
  return /^(?:\d+!)?\d+(?:\.\d+)*(?:(?:a|b|rc)\d+)?(?:\.post\d+)?(?:\.dev\d+)?(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?$/i.test(value)
    ? value
    : null;
}

function makeNotebookCells(envelope: RunArtifactEnvelope): Array<Record<string, unknown>> {
  if (envelope.module_id !== "pipeline-engineering" || !isRecord(envelope.payload.config)
    || !isRecord(envelope.payload.evaluation) || !isRecord(envelope.payload.summary)) {
    throw new Error("A mapped CSV Pipeline Engineering artifact is required for this notebook export.");
  }
  const config = envelope.payload.config;
  const evaluation = envelope.payload.evaluation;
  const summary = envelope.payload.summary;
  if (config.dataset_kind !== "mapped-csv" || !Array.isArray(evaluation.feature_names)
    || !Array.isArray(evaluation.class_names) || !Array.isArray(evaluation.cases)
    || typeof evaluation.source_sha256 !== "string" || !/^[a-f0-9]{64}$/.test(evaluation.source_sha256)
    || (evaluation.source_format !== undefined && !["csv", "tsv", "txt", "json"].includes(String(evaluation.source_format)))
    || typeof evaluation.target_name !== "string" || typeof evaluation.source_row_count !== "number"
    || typeof evaluation.included_row_count !== "number" || typeof config.random_state !== "number"
    || typeof config.select_features !== "number" || typeof config.pca_components !== "number"
    || typeof config.scaler !== "string" || typeof config.classifier !== "string" || !isRecord(config.hyperparameters)) {
    throw new Error("The saved artifact is missing validated CSV mapping or pipeline configuration.");
  }
  const featureNames = evaluation.feature_names;
  const classNames = evaluation.class_names;
  if (!featureNames.every((item) => typeof item === "string") || classNames.length !== 2
    || !classNames.every((item) => typeof item === "string") || evaluation.cases.length < 1
    || !evaluation.cases.every((item) => isRecord(item) && typeof item.row_id === "string")) {
    throw new Error("The saved artifact has invalid mapping names or held-out row identities.");
  }
  if (summary.status !== "complete" || summary.total_cases !== evaluation.cases.length
    || summary.evaluated_cases !== evaluation.cases.length
    || !evaluation.cases.every((item) => isRecord(item) && item.status === "evaluated")) {
    throw new Error("Notebook reproduction is available only for complete held-out evaluations; partial outcomes are not comparable to a refit over the full split.");
  }
  if (!Number.isInteger(config.select_features) || config.select_features < 1
    || !Number.isInteger(config.pca_components) || config.pca_components < 0
    || !Number.isInteger(config.random_state) || config.random_state !== 42
    || !["standard", "robust", "minmax"].includes(config.scaler)
    || !["logistic-regression", "decision-tree", "random-forest"].includes(config.classifier)) {
    throw new Error("The saved artifact has a pipeline configuration unsupported by the notebook exporter.");
  }

  const sourceFormat = evaluation.source_format === undefined ? "csv" : String(evaluation.source_format);
  const artifactSnapshot = JSON.stringify({ config, evaluation: { ...evaluation, source_format: sourceFormat }, summary });
  const numpyVersion = trustedVersion(envelope.provenance.numpy_version);
  const sklearnVersion = trustedVersion(envelope.provenance.scikit_learn_version);
  const pythonVersion = trustedVersion(envelope.provenance.python_version);
  const dependencyInstruction = numpyVersion && sklearnVersion
    ? `Dependencies used by the original run: numpy ${numpyVersion}; scikit-learn ${sklearnVersion}. Install them in a trusted local environment with \`python -m pip install "numpy==${numpyVersion}" "scikit-learn==${sklearnVersion}"\` before running.`
    : "The artifact's unsigned dependency version metadata is not recognized. Review dependency versions and install them manually in a trusted local environment; no command was generated from those values.";
  const intro = [
    "# Reproduce a local Confluence Pipeline Engineering run",
    "",
    `This notebook reads the original ${sourceFormat.toUpperCase()}-format file from a path you choose. It contains the run configuration, source SHA-256, mapping names, held-out row identities, and recorded metrics, but no uploaded feature rows.`,
    "",
    "The first code cell checks the source hash and mapped eligible-row count, then verifies that the stratified holdout has the same source row IDs. Blank targets and malformed nonblank numeric feature values are excluded; blank numeric features are retained and median-imputed by a pipeline fit only on training rows. It prints measured metrics beside the saved run. A different scikit-learn version can produce small numerical differences; the artifact records the original runtime version.",
    "",
    dependencyInstruction,
    "",
    `Original run: ${envelope.run_id} · Engine: ${envelope.engine_id} · Python ${pythonVersion ?? "unrecognized version metadata"}`,
    "",
    "Review the code and select your local source file before execution. Nothing in this notebook is run by Confluence.",
  ].join("\n");
  const code = `import csv
import hashlib
import io
import json
import re
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

# Embedded metadata is derived from the checksum-validated, closed artifact contract.
RUN = json.loads(${pythonString(artifactSnapshot)})
C = RUN["config"]
E = RUN["evaluation"]
EXPECTED = RUN["summary"]

# Select the exact local tabular file used for the saved run.
SOURCE_PATH = Path(input("Path to the original tabular file: ").strip()).expanduser()
source_bytes = SOURCE_PATH.read_bytes()
actual_sha256 = hashlib.sha256(source_bytes).hexdigest()
if actual_sha256 != E["source_sha256"]:
    raise ValueError("Source SHA-256 differs from the saved run; refusing to report a reproduction.")
source_text = source_bytes.decode("utf-8-sig", errors="strict")

def reject_duplicate_json_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("The JSON source contains a duplicate object key.")
        result[key] = value
    return result

def reject_nonstandard_json_constant(value):
    raise ValueError("The JSON source contains a non-standard numeric constant.")

def delimited_records(delimiter):
    records = list(csv.reader(io.StringIO(source_text, newline=""), delimiter=delimiter, strict=True))
    # Match csv-studio: blank records with no non-empty cells are omitted before row IDs are assigned.
    return [row for row in records if any(value != "" for value in row)]

def rows_from_records(records):
    if len(records) < 2:
        raise ValueError("The selected delimited file needs a header and at least one data row.")
    headers = [name.strip() for name in records[0]]
    if not headers or any(not name for name in headers) or len(set(headers)) != len(headers):
        raise ValueError("The selected delimited file has blank or duplicate normalized headers.")
    if any(len(row) != len(headers) for row in records[1:]):
        raise ValueError("The selected delimited file has a row with a different number of cells than its header.")
    return [{headers[index]: value for index, value in enumerate(row)} for row in records[1:]]

if E["source_format"] == "json":
    objects = json.loads(source_text, parse_int=lambda token: token, parse_float=lambda token: token,
                         parse_constant=reject_nonstandard_json_constant,
                         object_pairs_hook=reject_duplicate_json_keys)
    if not isinstance(objects, list) or not objects or not all(isinstance(row, dict) for row in objects):
        raise ValueError("The JSON source must be a non-empty array of flat row objects.")
    original_headers = list(objects[0].keys())
    headers = [name.strip() for name in original_headers]
    if not headers or any(not name for name in headers) or len(set(headers)) != len(headers):
        raise ValueError("The JSON source has blank or duplicate normalized headers.")
    raw_rows = []
    for obj in objects:
        # Compare original JSON keys before header trimming. A whitespace-padded key
        # must not be accepted as equivalent to the first row's normalized key.
        if len(obj) != len(original_headers) or set(obj) != set(original_headers):
            raise ValueError("Every JSON row must have the same exact keys as the first row.")
        normalized = {}
        for original_key, key in zip(original_headers, headers):
            value = obj[original_key]
            if isinstance(value, (dict, list)):
                raise ValueError("Nested JSON cells are not supported by this local dataset format.")
            normalized[key.strip()] = "" if value is None else str(value).lower() if isinstance(value, bool) else str(value)
        raw_rows.append(normalized)
else:
    if E["source_format"] == "csv":
        raw_rows = rows_from_records(delimited_records(","))
    elif E["source_format"] == "tsv":
        raw_rows = rows_from_records(delimited_records("\\t"))
    elif E["source_format"] == "txt":
        candidates = []
        for delimiter in (",", "\\t"):
            try:
                records = delimited_records(delimiter)
                if records and len(records[0]) > 1:
                    rows_from_records(records)
                    candidates.append(records)
            except (csv.Error, ValueError):
                continue
        if len(candidates) != 1:
            raise ValueError("TXT delimiter is ambiguous or the file is not consistently comma- or tab-delimited.")
        raw_rows = rows_from_records(candidates[0])

headers = list(raw_rows[0].keys()) if raw_rows else []
if not headers or len(set(name.strip() for name in headers)) != len(headers):
    raise ValueError("The source has no valid unique header row.")
headers = [name.strip() for name in headers]
needed = [*E["feature_names"], E["target_name"]]
if any(name not in headers for name in needed):
    raise ValueError("The selected file does not contain the saved feature and target mapping.")

if len(raw_rows) != E["source_row_count"]:
    raise ValueError("Parsed source row count differs from the saved run.")
X_rows, y_rows, row_ids = [], [], []
blank_target_rows = invalid_feature_rows = missing_feature_cells = 0
allow_missing_features = "missing_feature_cell_count" in E
for source_row_index, row in enumerate(raw_rows):
    label = (row.get(E["target_name"]) or "").strip()
    if not label:
        blank_target_rows += 1
        continue
    values = []
    row_missing_cells = 0
    valid_numeric_row = True
    for name in E["feature_names"]:
        text = (row.get(name) or "").strip()
        if not text:
            values.append(np.nan)
            row_missing_cells += 1
            continue
        if re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", text) is None:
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
    if row_missing_cells and not allow_missing_features:
        valid_numeric_row = False
    if not valid_numeric_row:
        invalid_feature_rows += 1
        continue
    if label not in E["class_names"]:
        raise ValueError("The source contains a target class absent from the saved mapping.")
    missing_feature_cells += row_missing_cells
    X_rows.append(values)
    y_rows.append(E["class_names"].index(label))
    row_ids.append(f"{E['source_sha256']}:{source_row_index}")

if len(X_rows) != E["included_row_count"]:
    raise ValueError("Mapped eligible-row count differs from the saved run.")
if allow_missing_features and (missing_feature_cells != E["missing_feature_cell_count"]
    or blank_target_rows != E["excluded_blank_target_count"]
    or invalid_feature_rows != E["excluded_invalid_feature_row_count"]):
    raise ValueError("Mapped missing-cell or row-exclusion counts differ from the saved run.")
X = np.asarray(X_rows, dtype=np.float64)
y = np.asarray(y_rows, dtype=np.int64)
indices = np.arange(len(y))
train_indices, test_indices = train_test_split(
    indices, test_size=len(E["cases"]), random_state=C["random_state"], stratify=y
)
expected_holdout_ids = [case["row_id"] for case in E["cases"]]
actual_holdout_ids = [row_ids[index] for index in test_indices]
if actual_holdout_ids != expected_holdout_ids:
    raise ValueError("The local split does not reproduce the saved ordered holdout row IDs.")

scalers = {"standard": StandardScaler, "robust": RobustScaler, "minmax": MinMaxScaler}
preprocessor = Pipeline([
    ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
    ("scale", scalers[C["scaler"]]()),
])
steps = [("preprocess", preprocessor), ("select", SelectKBest(f_classif, k=C["select_features"]))]
if C["pca_components"]:
    steps.append(("pca", PCA(n_components=C["pca_components"], random_state=C["random_state"])))
h = C["hyperparameters"]
if C["classifier"] == "logistic-regression":
    estimator = LogisticRegression(C=h["C"], max_iter=1000, random_state=C["random_state"])
elif C["classifier"] == "decision-tree":
    estimator = DecisionTreeClassifier(max_depth=h["max_depth"], random_state=C["random_state"])
else:
    estimator = RandomForestClassifier(n_estimators=h["n_estimators"], random_state=C["random_state"])
steps.append(("classifier", estimator))
model = Pipeline(steps)
model.fit(X[train_indices], y[train_indices])
all_missing_train = np.flatnonzero(np.isnan(X[train_indices]).all(axis=0))
if len(all_missing_train):
    print("Features with no observed training values; SimpleImputer retains and fills them with 0:",
          [E["feature_names"][index] for index in all_missing_train])
prediction = model.predict(X[test_indices])
scores = model.predict_proba(X[test_indices])
positive_scores = scores[:, 1]
y_test = y[test_indices]
observed = {
    "accuracy": float(accuracy_score(y_test, prediction)),
    "balanced_accuracy": float(balanced_accuracy_score(y_test, prediction)),
    "confusion_matrix": confusion_matrix(y_test, prediction, labels=[0, 1]).tolist(),
    "roc_auc": float(roc_auc_score(y_test, positive_scores)) if len(set(y_test)) == 2 else None,
    "average_precision": float(average_precision_score(y_test, positive_scores)) if np.any(y_test == 1) else None,
}
saved = {
    "accuracy": EXPECTED["accuracy"]["value"],
    "balanced_accuracy": EXPECTED["balanced_accuracy"]["value"],
    "confusion_matrix": EXPECTED["confusion_matrix"],
    "roc_auc": EXPECTED["roc_auc"]["value"],
    "average_precision": EXPECTED["average_precision"]["value"],
}
print("Original artifact metrics:", saved)
print("Reproduced metrics:", observed)
deltas = {
    name: (observed[name] - saved[name]) if observed[name] is not None and saved[name] is not None else None
    for name in ("accuracy", "balanced_accuracy", "roc_auc", "average_precision")
}
deltas["confusion_matrix"] = (np.asarray(observed["confusion_matrix"]) - np.asarray(saved["confusion_matrix"])).tolist()
print("Metric deltas (reproduced - recorded):", deltas)
`;
  const codeLines = code.split("\n").map((line) => `${line}\n`);
  return [
    { cell_type: "markdown", metadata: {}, source: intro.split("\n").map((line) => `${line}\n`) },
    { cell_type: "code", execution_count: null, metadata: {}, outputs: [], source: codeLines },
  ];
}

export function createPipelineArtifactNotebook(envelope: RunArtifactEnvelope): string {
  const pythonVersion = trustedVersion(envelope.provenance.python_version);
  const notebook = {
    cells: makeNotebookCells(envelope),
    metadata: {
      kernelspec: { display_name: "Python 3", language: "python", name: "python3" },
      language_info: { name: "python", version: pythonVersion ?? "" },
      confluence: { artifact_run_id: envelope.run_id, artifact_payload_sha256: envelope.payload_sha256 },
    },
    nbformat: 4,
    nbformat_minor: 5,
  };
  return `${JSON.stringify(notebook, null, 2)}\n`;
}

export function downloadPipelineArtifactNotebook(envelope: RunArtifactEnvelope): void {
  const content = createPipelineArtifactNotebook(envelope);
  const blob = new Blob([content], { type: "application/x-ipynb+json;charset=utf-8" });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = `confluence-pipeline-${envelope.run_id.slice(0, 8)}.ipynb`;
  anchor.click();
  URL.revokeObjectURL(url);
}
