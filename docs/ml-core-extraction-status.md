# ML core extraction status

## P1 slice: reusable scientific core and bounded local paths

Status: shared native core with bounded Pyodide worker operations; actual browser runtime compatibility and numerical parity are unverified.

### Scope and evidence

- Added installable `packages/ml-core` with a `confluence_ml` package.
- Extracted the existing seeded two-class `make_blobs` call, Logistic Regression/GaussianNB/Decision Tree/KNN/Random Forest probability grids, K-Means fit/grid/metrics, NumPy grid generation/bounds, sanitization, permutation importance and held-out Model Autopsy.
- Kept the public FastAPI request/response and routes. The existing `blobs` generator and logistic-regression grid helper delegate to the extracted functions; other dataset and model implementations remain in their existing modules.
- The full backend classification adapter still imports all classifier families at module load. The new `confluence_ml` modules directly import only LogisticRegression and the blob generator they need. With the pinned scikit-learn 1.6.1, importing its `linear_model` package transitively loads `sklearn.svm`; this is upstream package initialization. The import audit records that exception while confirming no other unrelated estimator families load. The browser should import the narrow core modules directly, not the backend adapter.
- Added a frozen numerical fixture captured before delegation and backend tests comparing feature values, labels, class order, and probability grid with tight tolerances. An import audit blocks pandas as an optional dependency and confirms the exercised core slice loads without FastAPI/router, pandas, scikit-image, UMAP, or unrelated estimator-family modules apart from scikit-learn's own `sklearn.svm` import.
- `backend/requirements.txt` references the local package; `backend/requirements-dev.txt` inherits that single package dependency. The backend Docker build context is the repository root so its image can install the package while retaining backend dataset assets.
- `backend/app/algorithms/autopsy.py` is now a compatibility import for `confluence_ml.algorithms.autopsy`; the API and the worker call the same failure-analysis computation. `build_autopsy_classifier` provides only the five classifier constructors currently admitted by the local path and does not import the FastAPI registry.
- The fixed worker exposes `operation="autopsy"` for synthetic `blobs` only, with a strict field/algorithm allowlist, seed 42, 1,000 sample maximum, test fraction 0.1–0.5, 20 failure-case maximum, 10 neighbor maximum and classifier-specific parameter bounds. It lazy-loads scikit-learn without loading scikit-image, which is only needed for visualization contours.
- Active P1 calibration work adds `confluence_ml.algorithms.calibration.held_out_calibration_diagnostics`. It shares the five-classifier factory; fits only on one stratified 75/25 training split; computes Brier score, log loss, 10-bin uniform reliability summaries and bounded raw holdout scores; rejects non-binary labels, non-finite inputs/probabilities, invalid class ordering and non-normalized probability rows. It fits no calibrator. The strict worker limits this synthetic pilot to 1,000 samples, 2–20 bins, seed 42 and the five `predict_proba` classifiers. The `/app` UI uses the measured output for an accessible reliability diagram/table and an explicitly non-optimized threshold slider.

### Validation

- Reference fixture: `backend/tests/fixtures/ml_core_blobs_logistic.json` (scikit-learn 1.6.1, NumPy 2.2.1, `C=1.0`, 12 samples, seed 42).
- Focused tests: `backend/tests/test_ml_core_slice.py`.
- Native focused test result: 3 passed after the import audit was configured to block optional pandas imports.
- Pyodide parity: not run in a browser. The preview pins Pyodide 0.27.7; its package registry lists scikit-learn 1.6.1 and scikit-image 0.25.0, matching those backend pins, while NumPy 2.0.2 and SciPy 1.14.1 differ from the native reference's NumPy 2.2.1 and SciPy 1.15.0. Package-list availability is not numerical parity evidence. See [Pyodide 0.27.7 packages](https://pyodide.org/en/0.27.7/usage/packages-in-pyodide.html) and [package loading guidance](https://pyodide.org/en/0.27.7/usage/loading-packages.html).
- The limited browser preview calls the extracted double-standardization helper used by the public logistic-regression visualization pipeline. A native regression test compares transformed points, bounds, probabilities, contour coordinates and metadata; a real Pyodide/browser comparison is still required.
- The current package is version `0.1.8`. Its reproducible builder uses `SOURCE_DATE_EPOCH=1704067200` unless the caller already sets a value. Two builds produced the same 17,316-byte wheel with SHA-256 `b835f9874a4ff84e579329ca568855b45b89c7e4aa38c252e11984cd654666ab`; the worker verifies that digest before importing the wheel from its zip path. The builder calls the installed setuptools backend in-process to avoid a Windows `pip wheel` subprocess stall observed during this slice.
- Current active worker wheel: `confluence_ml_core-0.1.14-py3-none-any.whl`, reproduced twice at 22,076 bytes / SHA-256 `31b6889b009bef443714ec2c6d157d5d0130197dd2865789399037504df2fe4a`. This package includes the shared calibration diagnostic core. The 0.1.8 facts above describe the historical first extraction wheel.
- The exact 0.1.8 wheel was imported via Python zipimport and used for a bounded seeded decision-tree autopsy. Native classifier factory parity tests compare five supported algorithms with the existing server registry on identical generated blobs. `backend/tests/test_ml_core_autopsy.py` plus `test_autopsy.py`: 25 passed; worker contract suite: 19 passed. The worker harness simulates Pyodide; it is not evidence of actual browser/WASM execution.

### Remaining work and risks

- Verify backend image build in a network-enabled environment; check `pip install -r requirements.txt` from `backend/` and `pip install -r requirements-dev.txt`.
- Decide and test the Pyodide/scikit-learn version matrix. No real Pyodide parity is claimed for previews or Autopsy.
- Worker protocol, progress, cancellation, strict request allowlists, version pinning and wheel checksum verification exist. Verify runtime download, browser parity, CSP behavior, package weight and privacy/network trace before switching any broader frontend route.
- Calibration core and worker contract tests are added on the active branch but not run locally per the requested phase-level test cadence. PR CI and an actual Pyodide browser parity run remain outstanding; do not infer full calibration correctness from the wheel build or test code alone.
- Continue extracting remaining algorithms, datasets/loaders, metrics, explanations, comparison and training frames only after contracts and parity fixtures exist.
- Dataset I/O, registry initialization, PCA, contours, and non-blob synthetic generators are outside this slice.
