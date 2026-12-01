# Pipeline engineering and leakage lesson

**Requirement IDs:** ML-01, ML-03, CORE-03, MIG-01, ARCH-02, COMPUTE-01, COST-01, QA-01
**Status:** in progress; implementation is on `codex/p1-local-pipeline-lab`. Phase tests and browser parity are deferred to the P1 gate.

## What the lab computes

The `/labs/pipelines` route creates a deterministic, synthetic binary classification table with numeric features, a categorical `region`, missing numeric and categorical values, and either a real label signal or shuffled null-signal labels. The generated table is a teaching fixture; it does not support claims about an uploaded or real-world dataset.

The proper path uses `train_test_split(..., stratify=y, random_state=42)` first, then fits a scikit-learn `Pipeline` containing a `ColumnTransformer`, `SelectKBest`, optional PCA, and one of the existing Logistic Regression, Decision Tree, or Random Forest estimators. Numeric columns receive median imputation and the selected scaler. The categorical column receives most-frequent imputation and one-hot encoding. The whole pipeline is fitted on the training partition only; the held-out partition is transformed and scored after fitting.

The output records each graph node's input/output schema, fit state, fit scope, row counts, measured raw/preprocessed/final examples, and actual train/holdout accuracy, balanced accuracy, threshold scores and confusion matrices. Before/after histograms use finite training rows for the first numeric feature and state the separate measured scales. The threshold control recomputes rates from returned scores; it does not fit or calibrate a model.

## Isolated leakage demonstration

The optional teaching mode fits imputation, encoding and scaling on all rows, fits supervised feature selection on all rows and labels, and fits optional PCA on all feature rows before the model split. The graph moves the split after those transforms to show the information flow. Its warning identifies holdout metrics as invalid estimates of generalization. The mode is explicitly opt-in, separate from the proper default, and uses only seeded synthetic examples.

The generated leakage `.py` file intentionally reproduces that wrong ordering and labels its score invalid. The proper `.py` file uses a single sklearn pipeline fitted after the split. Both scripts regenerate the same seeded synthetic table and chosen settings locally, and record the runtime NumPy/scikit-learn versions for the closest numerical reproduction; no server executes exported code.

## Resource and privacy boundaries

- Local Pyodide Web Worker only; no network request contains dataset or result values.
- First use downloads the pinned Pyodide runtime assets from jsDelivr and the versioned core wheel from the app's static origin; offline-after-cache behavior is not yet verified.
- Fixed worker command and strict request allowlist; no arbitrary Python is accepted or evaluated.
- 120–1,000 rows, 8–64 numeric features, fixed seed 42, and bounded classifier parameters.
- Only scikit-learn is loaded for this lesson; scikit-image is not required.
- No user upload, cloud persistence, or API fallback is represented as implemented by this lesson.

## Verification still required

The Python numerical/fit-scope tests, worker contract tests, route contract, typecheck/build, native-vs-Pyodide comparisons and actual browser run are added or planned, but are not evidence until they are executed at the P1 phase gate. Verify that a real Pyodide run matches native Python within documented tolerances, the worker cancellation/progress behavior is correct, exports execute against the same captured data, keyboard and screen-reader flow works, and the route remains usable on mobile. Do not mark ML-01, ML-03, CORE-03, or P1 complete from this slice alone.
