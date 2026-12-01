# ML-02 local robustness and shift diagnostics

## Scope

The current pilot is a bounded teaching experiment on the seeded, two-feature `blobs` generator and the five existing probability-classifier constructors. It fits one classifier on a target-stratified 75/25 split and evaluates raw positive-class scores on the holdout. The same fitted classifier and the same decision threshold are used before and after the controlled change.

The browser worker accepts only the `robustness` operation with an explicit field allowlist, a supported classifier, 40–1,000 generated rows, noise in `[0, 5]`, seed `42`, a feature index in `{0, 1}`, a feature shift in `[-5, 5]`, or requested positive prevalence in `[0.1, 0.9]`. The worker imports the versioned shared Python wheel after verifying its SHA-256. It does not accept Python or arbitrary model code.

## Experiments and calculations

**Covariate perturbation** adds a selected constant only to the corresponding feature in each baseline holdout row. The labels and row count remain unchanged. For each feature, PSI compares the baseline and shifted holdout bin shares using quantile edges derived only from training feature values. Values outside the training range remain in the first/last bin. A `0.5` count pseudocount prevents `log(0)`; the UI presents PSI descriptively and assigns no universal threshold.

**Label-prevalence resampling** samples holdout rows with replacement within each observed class to approach the requested positive prevalence. It preserves sampled within-class feature vectors, changes labels only by selecting rows, and does not refit the classifier. The realized fraction is reported because counts are integral. Duplicate rows can occur, so the UI omits shifted-side binomial Wilson intervals; baseline-side intervals remain descriptive.

At the selected threshold, the UI recomputes confusion counts and selection rate, accuracy, balanced accuracy, TPR, FPR and precision directly from the returned raw score rows. Rates with zero denominators are unavailable. Wilson intervals are shown on independent holdout proportions where the denominator exists. The balanced-accuracy point estimate is the arithmetic mean of class-specific recalls; no combined interval is presented.

## Interpretation and limitations

- This is synthetic, seeded, single-split evidence. The feature perturbation and bootstrap are controlled demonstrations, not observed deployment drift.
- A changed distribution does not prove performance changed, and a changed metric does not identify the cause.
- Label-resampling intervals are omitted because repeated rows are not independent observations. Repeatedly changing the controls and reading one holdout can still overfit that holdout.
- Feature-slice/fairness diagnostics and shift diagnostics answer different questions. Neither establishes legal fairness, protected-group status, causality, or generalization to a deployment population.
- The worker harness is a mocked Pyodide contract test. Until the browser/WASM path is exercised and numerical parity is measured, native Python results do not establish browser parity.

## Deferred checks

Added tests (not yet executed under the requested phase-level cadence): `backend/tests/test_ml_core_robustness.py`, `frontend/tests/compute/robustness-metrics.test.mjs`, local-route eligibility assertions, and the robustness cases in `frontend/scripts/test-local-kmeans-worker.cjs`.

Planned P1-gate commands from the workspace root (PowerShell; run only after P1 is complete):

```powershell
$env:PYTHONPATH = 'packages/ml-core/src'
python -m pytest -q backend/tests/test_ml_core_robustness.py
node --experimental-strip-types --test frontend/tests/compute/local-first-routing.test.mjs frontend/tests/compute/robustness-metrics.test.mjs
npm --prefix frontend run test:local-kmeans-worker
```

No command above has been run locally for this slice. PR CI, if triggered before the P1 phase gate, is recorded separately and does not substitute for the planned phase-level suite or actual browser/Pyodide parity.
