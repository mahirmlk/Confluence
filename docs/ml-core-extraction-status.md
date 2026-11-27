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
- Pyodide parity: not run. Current repository pins scikit-learn 1.6.1; the available current Pyodide package set noted during P1 review uses scikit-learn 1.8.0. That version difference needs a dedicated compatibility/parity run before any browser runtime claim.
- Package installation was not verified in this sandbox: pip build isolation attempted to reach PyPI for setuptools, but network name resolution is unavailable. Tests ran with the package's `src` directory on `PYTHONPATH`.
- Pyodide package-list lookup on 2026-11-27: the current stable package registry lists scikit-learn 1.8.0, while the 0.27.5 registry lists 1.6.1, matching this repository's pin. These registries establish package availability only; they do not establish that the full extracted wheel, browser APIs, or numerical outputs work. See [current stable packages](https://pyodide.org/en/stable/usage/packages-in-pyodide.html), [Pyodide 0.27.5 packages](https://pyodide.org/en/0.27.5/usage/packages-in-pyodide.html), and [package loading guidance](https://pyodide.org/en/stable/usage/loading-packages.html).

### Remaining work and risks

- Verify the package build/install and backend image build in a network-enabled environment; check `pip install -r requirements.txt` from `backend/` and `pip install -r requirements-dev.txt`.
- Decide and test the Pyodide/scikit-learn version matrix. No Pyodide parity is claimed.
- Add shared browser worker protocol, cancellation/progress, package loading and browser parity before switching any frontend route.
- Continue extracting remaining algorithms, datasets/loaders, metrics, explanations, comparison and training frames only after contracts and parity fixtures exist.
- Dataset I/O, registry initialization, PCA, contours, and non-blob synthetic generators are outside this slice.
