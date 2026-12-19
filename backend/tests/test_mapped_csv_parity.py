import json
import csv
import hashlib
import io
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from confluence_ml.algorithms.autopsy import build_failure_autopsy
from confluence_ml.algorithms.classification import (
    build_autopsy_classifier,
    run_uploaded_classification_visualization,
)
from app.algorithms.classification import CLASSIFICATION_ALGORITHMS, fit_and_predict_grid
from app.pipeline import run_pipeline


FIXTURE = (
    Path(__file__).resolve().parents[2]
    / "frontend"
    / "tests"
    / "fixtures"
    / "mapped-csv-classification-v1.json"
)


def _load_fixture():
    payload = json.loads(FIXTURE.read_text(encoding="utf-8"))
    source_bytes = FIXTURE.with_suffix(".csv").read_bytes().replace(b"\r\n", b"\n")
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    source_rows = list(csv.DictReader(io.StringIO(source_bytes.decode("utf-8"))))
    mapped_rows = [
        (index, row)
        for index, row in enumerate(source_rows)
        if row["signal left"].strip() and row["signal right"].strip() and row["target"].strip()
    ]
    class_names = sorted({row["target"] for _, row in mapped_rows})
    assert payload["schema_version"] == 1
    assert payload["source_sha256"] == source_sha256
    assert payload["feature_names"] == ["signal left", "signal right"]
    assert payload["class_names"] == class_names
    assert payload["X"] == [
        [float(row["signal left"]), float(row["signal right"])] for _, row in mapped_rows
    ]
    assert payload["y"] == [class_names.index(row["target"]) for _, row in mapped_rows]
    assert payload["row_ids"] == [f"{source_sha256}:{index}" for index, _ in mapped_rows]
    assert len(payload["X"]) == len(payload["y"]) == len(payload["row_ids"])
    assert len(set(payload["row_ids"])) == len(payload["row_ids"])
    return payload


def test_mapped_csv_classifier_preserves_input_order_and_legacy_visualization():
    fixture = _load_fixture()
    X = np.asarray(fixture["X"], dtype=np.float64)
    y = np.asarray(fixture["y"], dtype=np.int64)

    core = run_uploaded_classification_visualization(
        X,
        y,
        fixture["algorithm"],
        fixture["hyperparameters"],
        resolution=fixture["resolution"],
        minimum_resolution=20,
    )
    legacy = run_pipeline(
        X,
        y,
        fixture["algorithm"],
        fixture["hyperparameters"],
        fit_and_predict_grid,
        resolution=fixture["resolution"],
        dataset_name="uploaded",
    )

    np.testing.assert_array_equal(np.asarray(core["points_y"], dtype=np.int64), y)
    np.testing.assert_allclose(core["points_x"], legacy["points_x"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(core["grid"], legacy["grid"], rtol=1e-10, atol=1e-12)


def test_mapped_csv_autopsy_matches_seeded_holdout_metrics_and_source_row_identity():
    fixture = _load_fixture()
    X = np.asarray(fixture["X"], dtype=np.float64)
    y = np.asarray(fixture["y"], dtype=np.int64)
    params = fixture["hyperparameters"]
    seed = fixture["random_state"]
    test_fraction = fixture["test_fraction"]
    indices = np.arange(len(y))
    train_indices, test_indices = train_test_split(
        indices, test_size=test_fraction, random_state=seed, stratify=y
    )
    reference = Pipeline([
        ("scale", StandardScaler()),
        ("classifier", CLASSIFICATION_ALGORITHMS[fixture["algorithm"]](params)),
    ])
    reference.fit(X[train_indices], y[train_indices])
    expected_predictions = reference.predict(X[test_indices]).astype(np.int64)

    result = build_failure_autopsy(
        Pipeline([
            ("scale", StandardScaler()),
            ("classifier", build_autopsy_classifier(fixture["algorithm"], params)),
        ]),
        X,
        y,
        fixture["feature_names"],
        algorithm=fixture["algorithm"],
        hyperparameters=params,
        dataset_name="uploaded-csv",
        noise=0.0,
        n_samples=len(X),
        requested_n_samples=len(X),
        test_fraction=test_fraction,
        random_state=seed,
        max_cases=fixture["max_cases"],
        neighbor_count=fixture["neighbor_count"],
        engine="Python scientific core",
    )

    assert result["split"]["random_state"] == seed
    assert result["split"]["test_fraction"] == test_fraction
    assert result["split"]["train_size"] == len(train_indices)
    assert result["split"]["test_size"] == len(test_indices)
    assert result["split"]["train_sample_ids"] == train_indices.tolist()
    assert result["split"]["holdout_sample_ids"] == test_indices.tolist()
    assert result["metrics"]["accuracy"] == round(float(accuracy_score(y[test_indices], expected_predictions)), 6)
    assert result["metrics"]["balanced_accuracy"] == round(float(balanced_accuracy_score(y[test_indices], expected_predictions)), 6)
    assert result["metrics"]["confusion_matrix"] == confusion_matrix(
        y[test_indices], expected_predictions, labels=reference.classes_
    ).tolist()
    expected_failure_indices = test_indices[expected_predictions != y[test_indices]].tolist()
    actual_failure_indices = [failure["sample_id"] for failure in result["failures"]]
    assert expected_failure_indices, "fixture must exercise the worker's failure-to-source-row mapping"
    assert actual_failure_indices == expected_failure_indices[: fixture["max_cases"]]
    # The Python core returns mapped-row indices; the fixed worker's static contract
    # test verifies that those indices select the corresponding CSV source row IDs.
    assert result["metrics"]["errors"] == len(expected_failure_indices)
