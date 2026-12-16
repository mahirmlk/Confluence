"""Numerical and fit-scope contracts for the local pipeline lesson."""

import pytest
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score

from confluence_ml.algorithms.pipeline import run_mapped_csv_pipeline_experiment, run_pipeline_experiment
from confluence_ml.datasets.pipeline import make_pipeline_dataset


def test_mixed_tabular_generator_is_seeded_and_includes_missing_numeric_and_category_values():
    first = make_pipeline_dataset(160, 12, dataset_kind="signal", random_state=42)
    second = make_pipeline_dataset(160, 12, dataset_kind="signal", random_state=42)
    same_or_both_missing = (first[0] == second[0]) | ((first[0] != first[0]) & (second[0] != second[0]))
    assert same_or_both_missing.all()
    assert (first[1] == second[1]).all()
    assert first[2][-1] == "region"
    assert any(value != value for value in first[0].flat)


def test_proper_pipeline_fits_every_transform_on_training_rows_and_returns_measured_examples():
    result = run_pipeline_experiment(
        dataset_kind="signal", n_samples=160, n_features=12, scaler="robust",
        select_features=6, pca_components=3, classifier="logistic-regression",
        hyperparameters={"C": 0.8}, leakage=False, random_state=42,
    )
    assert result["split"]["n_train"] + result["split"]["n_test"] == 160
    assert result["split"]["test_fraction"] == result["split"]["n_test"] / 160
    assert all(node["fit_rows"] == result["split"]["n_train"] for node in result["nodes"] if node["id"] in {"preprocess", "select", "pca"})
    assert all(node["fit_scope"] == "training rows only" for node in result["nodes"] if node["id"] in {"preprocess", "select", "pca"})
    assert result["nodes"][2]["output_columns"][-1].startswith("region_")
    assert len(result["final_preview_columns"]) == 3
    assert len(result["final_preview"]) == min(5, result["split"]["n_test"])
    assert result["preprocess_distribution"]["before"]["count"] <= result["split"]["n_train"]
    assert result["preprocess_distribution"]["after"]["count"] == result["split"]["n_train"]
    assert "Pipeline" in result["python_example"]
    assert "X_train, X_test" in result["python_example"]
    assert result["nodes"][1]["id"] == "split"
    assert result["nodes"][1]["fit_scope"] == "labels only"


def test_intentional_leakage_mode_is_marked_and_reports_actual_full_data_fit_scopes():
    result = run_pipeline_experiment(
        dataset_kind="null", n_samples=160, n_features=16, select_features=6,
        pca_components=3, classifier="logistic-regression", leakage=True,
    )
    assert result["leakage_warning"]
    for name in ("preprocess", "select", "pca"):
        node = next(node for node in result["nodes"] if node["id"] == name)
        assert node["fit_rows"] == 160
        assert node["fit_scope"] == "all rows before split (intentional leakage)"
    assert [node["id"] for node in result["nodes"]] == ["dataset", "preprocess", "select", "pca", "split", "model", "evaluation"]
    assert result["nodes"][4]["fit_scope"] == "defined after learned transforms (intentional leakage)"
    assert "INTENTIONAL LEAKAGE" in result["python_example"]
    assert result["test_metrics"]["scores"]


@pytest.mark.parametrize("leakage", [False, True])
def test_exported_script_recreates_the_measured_table_and_runs_in_its_selected_order(leakage):
    options = {
        "dataset_kind": "null", "n_samples": 120, "n_features": 8,
        "select_features": 4, "pca_components": 2, "leakage": leakage,
    }
    result = run_pipeline_experiment(**options)
    namespace = {}
    exec(compile(result["python_example"], "<pipeline-export>", "exec"), namespace)
    expected_X, expected_y, _, _ = make_pipeline_dataset(
        options["n_samples"], options["n_features"], dataset_kind=options["dataset_kind"], random_state=42,
    )
    same_or_both_missing = (namespace["X"] == expected_X) | (
        (namespace["X"] != namespace["X"]) & (expected_X != expected_X)
    )
    assert same_or_both_missing.all()
    assert np.array_equal(namespace["y"], expected_y)
    estimator = namespace["model"] if leakage else namespace["pipeline"]
    predictions = estimator.predict(namespace["X_test"])
    metrics = result["test_metrics"]
    assert accuracy_score(namespace["y_test"], predictions) == pytest.approx(metrics["accuracy"], abs=1e-12)
    assert balanced_accuracy_score(namespace["y_test"], predictions) == pytest.approx(metrics["balanced_accuracy"], abs=1e-12)
    probabilities = estimator.predict_proba(namespace["X_test"])
    positive_index = list(estimator.classes_).index(1)
    np.testing.assert_allclose(
        probabilities[:, positive_index],
        [row["probability"] for row in metrics["scores"]],
        rtol=1e-12, atol=1e-12,
    )
    split_index = result["python_example"].index("train_test_split(")
    if leakage:
        assert result["python_example"].index("preprocessor.fit_transform(X)") < split_index
        assert result["python_example"].index("selector.fit_transform(X_all, y)") < split_index
        assert "Invalid leaked holdout accuracy" in result["python_example"]
    else:
        assert result["python_example"].index("pipeline.fit(X_train, y_train)") > split_index
        assert "Holdout accuracy:" in result["python_example"]


@pytest.mark.parametrize("classifier,params", [
    ("logistic-regression", {"C": 1}),
    ("decision-tree", {"max_depth": 5}),
    ("random-forest", {"n_estimators": 10}),
])
def test_existing_classifier_factory_runs_inside_a_training_pipeline(classifier, params):
    result = run_pipeline_experiment(
        n_samples=120, n_features=8, select_features=4,
        classifier=classifier, hyperparameters=params,
    )
    assert 0 <= result["test_metrics"]["accuracy"] <= 1
    assert len(result["test_metrics"]["scores"]) == result["split"]["n_test"]
    assert len(result["test_metrics"]["confusion_matrix"]) == 2


@pytest.mark.parametrize("overrides", [
    {"dataset_kind": "custom"},
    {"scaler": "unknown"},
    {"classifier": "unsupported"},
    {"select_features": 0},
    {"select_features": 100},
    {"pca_components": 10},
    {"n_samples": 40},
    {"random_state": 7},
    {"leakage": "true"},
    {"hyperparameters": {"user_code": 1}},
    {"hyperparameters": {"C": float("inf")}},
    {"hyperparameters": {"C": 0}},
    {"n_features": 200},
])
def test_pipeline_rejects_unsupported_or_unbounded_settings(overrides):
    options = {"n_samples": 160, "n_features": 12, "select_features": 6}
    options.update(overrides)
    with pytest.raises(ValueError):
        run_pipeline_experiment(**options)


def mapped_csv_options(**overrides):
    source_hash = "ab" * 32
    n_rows = 160
    y = [index % 2 for index in range(n_rows)]
    X = [[float(index % 13), float((index % 5) - 2)] for index in range(n_rows)]
    options = {
        "X": X, "y": y, "feature_names": ["measurement_a", "measurement_b"],
        "target_name": "outcome", "class_names": ["negative", "positive"],
        "source_sha256": source_hash, "row_ids": [f"{source_hash}:{index}" for index in range(n_rows)],
        "source_row_count": 164, "excluded_row_count": 4,
        "excluded_blank_target_count": 3, "excluded_invalid_feature_row_count": 1,
        "scaler": "standard", "select_features": 2, "pca_components": 1,
        "classifier": "logistic-regression", "hyperparameters": {"C": 1.0}, "random_state": 42,
    }
    options.update(overrides)
    return options


def test_mapped_csv_pipeline_fits_only_training_rows_and_keeps_source_lineage_without_raw_table():
    options = mapped_csv_options()
    result = run_mapped_csv_pipeline_experiment(**options)

    assert result["config"]["dataset_kind"] == "mapped-csv"
    assert result["config"]["leakage"] is False
    assert all(node["fit_rows"] == result["split"]["n_train"]
               for node in result["nodes"] if node["id"] in {"preprocess", "select", "pca"})
    assert all(node["fit_scope"] == "training rows only"
               for node in result["nodes"] if node["id"] in {"preprocess", "select", "pca"})
    assert result["input_schema"]["target_name"] == "outcome"
    assert result["raw_preview_columns"] == ["measurement_a", "measurement_b", "outcome"]
    assert result["dataset"] == {
        "source_sha256": options["source_sha256"],
        "feature_names": options["feature_names"], "target_name": "outcome",
        "class_names": ["negative", "positive"], "source_row_count": 164,
        "included_row_count": 160, "excluded_row_count": 4,
        "excluded_blank_target_count": 3, "excluded_invalid_feature_row_count": 1,
        "missing_feature_cell_count": 0,
    }
    assert len(result["split"]["train_row_ids"]) == result["split"]["n_train"]
    assert len(result["split"]["test_row_ids"]) == result["split"]["n_test"]
    assert set(result["split"]["train_row_ids"]).isdisjoint(result["split"]["test_row_ids"])
    assert result["split"]["random_state"] == 42
    assert result["evaluation_version"] == "binary-classification-v1"
    assert result["holdout_score_order"] == [0, 1]
    assert result["holdout_positive_class_id"] == 1
    assert len(result["holdout_cases"]) == result["split"]["n_test"]
    assert [case["row_id"] for case in result["holdout_cases"]] == result["split"]["test_row_ids"]
    assert all(case["status"] == "evaluated" and case["expected_class"] in (0, 1)
               and case["predicted_class"] in (0, 1) and len(case["class_scores"]) == 2
               and abs(sum(case["class_scores"]) - 1) < 1e-8 for case in result["holdout_cases"])
    assert "CSV_PATH = \"replace-with-original.csv\"" in result["python_example"]
    assert "EXPECTED_SHA256" in result["python_example"]
    assert "rows are not embedded" in result["python_example"]
    assert "measurement_a" not in result["python_example"] or "FEATURE_NAMES = ['measurement_a'" in result["python_example"]
    assert "X" not in result or not isinstance(result.get("X"), list)
    assert len(result["raw_preview"]) <= 5
    assert all(not any(feature in case for feature in options["feature_names"]) for case in result["holdout_cases"])


@pytest.mark.parametrize("overrides", [
    {"row_ids": [f"{'ab' * 32}:{index}" for index in range(159)] + [f"{'ab' * 32}:0159"]},
    {"excluded_row_count": 3},
    {"source_sha256": "not-a-hash"},
    {"X": [[float("nan"), 1.0]] * 160},
    {"y": [0] * 160},
])
def test_mapped_csv_pipeline_rejects_bad_lineage_incomplete_rows_and_single_class(overrides):
    with pytest.raises(ValueError):
        run_mapped_csv_pipeline_experiment(**mapped_csv_options(**overrides))


def test_mapped_csv_pipeline_cannot_use_the_intentional_leakage_demonstration():
    with pytest.raises(ValueError, match="disabled for user-mapped data"):
        run_pipeline_experiment(
            dataset_kind="signal", n_samples=160, n_features=2, scaler="standard", select_features=2,
            pca_components=0, classifier="logistic-regression", hyperparameters={"C": 1},
            leakage=True, random_state=42, mapped_data={"X": [], "y": []},
        )


def test_mapped_csv_pipeline_retains_blank_features_and_reports_training_only_imputation():
    options = mapped_csv_options()
    from sklearn.model_selection import train_test_split

    train_indices, test_indices = train_test_split(
        np.arange(len(options["y"])), test_size=0.25, random_state=42,
        stratify=np.asarray(options["y"]),
    )
    holdout_only = set(test_indices.tolist())
    options["X"] = [
        [float(index) if index in holdout_only else None, None if index % 17 == 0 else float((index % 5) - 2)]
        for index in range(len(options["y"]))
    ]
    options["missing_feature_cell_count"] = sum(value is None for row in options["X"] for value in row)
    result = run_mapped_csv_pipeline_experiment(**options)

    assert result["dataset"]["missing_feature_cell_count"] == options["missing_feature_cell_count"]
    assert result["input_schema"]["missing_cells"] == options["missing_feature_cell_count"]
    assert result["input_schema"]["all_missing_fit_features"] == ["measurement_a"]
    assert result["input_schema"]["all_missing_fit_value"] == 0.0
    assert result["dataset"]["excluded_blank_target_count"] == 3
    assert result["dataset"]["excluded_invalid_feature_row_count"] == 1
    assert result["dataset"]["included_row_count"] + result["dataset"]["excluded_row_count"] == result["dataset"]["source_row_count"]
    assert result["split"]["train_row_ids"] == [options["row_ids"][int(index)] for index in train_indices]
    assert result["split"]["test_row_ids"] == [options["row_ids"][int(index)] for index in test_indices]
    assert all(node["fit_scope"] == "training rows only" for node in result["nodes"] if node["id"] in {"preprocess", "select", "pca"})
    assert "blank numeric cells are retained" in result["python_example"]
    assert "EXPECTED_MISSING_FEATURE_CELLS" in result["python_example"]
    assert result["python_example"].index("if not valid_numeric_row:") < result["python_example"].index("if label not in CLASS_NAMES:")


def test_mapped_csv_pipeline_rejects_inconsistent_missing_and_exclusion_counts():
    with pytest.raises(ValueError, match="exclusion reasons"):
        run_mapped_csv_pipeline_experiment(**mapped_csv_options(excluded_blank_target_count=2))
    with pytest.raises(ValueError, match="missing-cell count"):
        run_mapped_csv_pipeline_experiment(**mapped_csv_options(X=[[None, 1.0]] * 160, missing_feature_cell_count=1))


def test_mapped_csv_pipeline_requires_explicit_exclusion_reason_counts():
    options = mapped_csv_options()
    del options["excluded_blank_target_count"]
    with pytest.raises(TypeError, match="excluded_blank_target_count"):
        run_mapped_csv_pipeline_experiment(**options)
