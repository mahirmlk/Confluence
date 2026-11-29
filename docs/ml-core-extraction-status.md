# ML core extraction status

## P1 slice: deterministic blobs and logistic regression

Status: implemented as a native Python extraction slice; Pyodide compatibility is unverified.

### Scope and evidence

- Added installable `packages/ml-core` with a `confluence_ml` package.
- Extracted the existing seeded two-class `make_blobs` call, logistic-regression construction, probability-grid evaluation, and NumPy grid generation/bounds.
- Kept the public FastAPI request/response and routes. The existing `blobs` generator and logistic-regression grid helper delegate to the extracted functions; other dataset and model implementations remain in their existing modules.
- The full backend classification adapter still imports all classifier families at module load. The new `confluence_ml` modules directly import only LogisticRegression and the blob generator they need. With the pinned scikit-learn 1.6.1, importing its `linear_model` package transitively loads `sklearn.svm`; this is upstream package initialization. The import audit records that exception while confirming no other unrelated estimator families load. The browser should import the narrow core modules directly, not the backend adapter.
- Added a frozen numerical fixture captured before delegation and backend tests comparing feature values, labels, class order, and probability grid with tight tolerances. An import audit blocks pandas as an optional dependency and confirms the exercised core slice loads without FastAPI/router, pandas, scikit-image, UMAP, or unrelated estimator-family modules apart from scikit-learn's own `sklearn.svm` import.
- `backend/requirements.txt` references the local package; `backend/requirements-dev.txt` inherits that single package dependency. The backend Docker build context is the repository root so its image can install the package while retaining backend dataset assets.

### Validation

- Reference fixture: `backend/tests/fixtures/ml_core_blobs_logistic.json` (scikit-learn 1.6.1, NumPy 2.2.1, `C=1.0`, 12 samples, seed 42).
- Focused tests: `backend/tests/test_ml_core_slice.py`.
- Native focused test result: 3 passed after the import audit was configured to block optional pandas imports.
- Pyodide parity: not run in a browser. The preview pins Pyodide 0.27.7; its package registry lists scikit-learn 1.6.1 and scikit-image 0.25.0, matching those backend pins, while NumPy 2.0.2 and SciPy 1.14.1 differ from the native reference's NumPy 2.2.1 and SciPy 1.15.0. Package-list availability is not numerical parity evidence. See [Pyodide 0.27.7 packages](https://pyodide.org/en/0.27.7/usage/packages-in-pyodide.html) and [package loading guidance](https://pyodide.org/en/0.27.7/usage/loading-packages.html).
- The limited browser preview calls the extracted double-standardization helper used by the public logistic-regression visualization pipeline. A native regression test compares transformed points, bounds, probabilities, contour coordinates and metadata; a real Pyodide/browser comparison is still required.
- The package is versioned as `0.1.6`. Its reproducible builder is `packages/ml-core/scripts/build_wheel.py`; it uses `SOURCE_DATE_EPOCH=1704067200` unless the caller already sets the value. Two independent builds produced the same 8,680-byte wheel with SHA-256 `cd4af4b4638b51e54d3157df2264fc814556b2ca0d7a18670e8077380af43705`. The checked-in browser asset has the same digest, and the worker checks this digest before adding the wheel to Pyodide's zip import path.
- The deterministic wheel was imported with Python's zip importer and exercised for logistic regression, K-Means and held-out permutation importance. The exact bundled asset was also installed into a clean temporary target with pip; its logistic and K-Means paths returned finite 12×12 grids, and held-out permutation importance returned two feature results on 25 held-out rows. Browser Pyodide installation/runtime parity has not been verified. Frontend worker-harness coverage validates the versioned URL and digest against the bundled asset.

### Remaining work and risks

- Verify backend image build in a network-enabled environment; check `pip install -r requirements.txt` from `backend/` and `pip install -r requirements-dev.txt`.
- Decide and test the Pyodide/scikit-learn version matrix. No Pyodide parity is claimed.
- Worker protocol, progress, cancellation, strict request allowlists, version pinning and wheel checksum verification exist for the preview path. Verify runtime download, browser parity, CSP behavior, package weight and privacy/network trace before switching any broader frontend route.
- Continue extracting remaining algorithms, datasets/loaders, metrics, explanations, comparison and training frames only after contracts and parity fixtures exist.
- Dataset I/O, registry initialization, PCA, contours, and non-blob synthetic generators are outside this slice.
