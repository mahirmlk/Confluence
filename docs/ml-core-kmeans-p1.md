# P1 local K-Means slice

## Scope

This dependent branch extends the one-path Pyodide preview with exactly one additional request: K-Means on the generated two-dimensional `blobs` dataset. The existing API-backed Run button remains the default. The local action is explicitly opt-in and unavailable for uploads, custom points, other datasets, or other clusterers.

The local worker reuses the Python `make_blobs_dataset`, grid helpers, and extracted `fit_kmeans_visualization` implementation through the versioned `confluence-ml-core` wheel. The FastAPI clustering adapter now calls the same K-Means helper. The shared estimator remains `KMeans(n_clusters=k, random_state=42, n_init=10)` and assigns the grid with `model.predict()`; the five-neighbor surrogate is not used for K-Means.

## Data and preprocessing semantics

- Synthetic blobs use `n_classes=2`, generated seed 42, `cluster_std=noise`, and the user's selected sample count. The original blob class labels color the sample points; they are not cluster labels or evaluation targets for K-Means.
- The legacy visualization pipeline always applies `StandardScaler` before its 2D branch. For this two-feature dataset no PCA or second algorithm-specific transform follows. The local path applies the same single scaler.
- The `viz_metadata.scaled` field now reports that the always-on standardization occurred. This corrects the former false value for K-Means and other algorithms whose optional second scaling step was off. Backend numeric coordinates, grid, and clustering metrics remain unchanged.
- Cluster IDs are arbitrary. Tests compare predicted grid partitions with adjusted Rand index rather than treating integer IDs as semantic classes.
- Metrics are silhouette, Davies–Bouldin, Calinski–Harabasz, and K-Means inertia on the transformed samples; grid assignment is estimator `predict()`. These are descriptive cluster metrics, not supervised accuracy.

## Bounds, privacy, and runtime

The fixed worker accepts only `algorithm=kmeans`, `dataset_name=blobs`, and `n_clusters` from 2–10 (strictly less than sample count). Shared bounds are 10–1,000 samples, noise 0–5, and grid resolution 10–120. It does not accept uploaded data, raw Python, URLs, or extra request fields. The existing pinned Pyodide runtime is reused; K-Means lazy-loads scikit-learn, while the logistic preview additionally loads scikit-image for contour extraction. The pure-Python wheel is versioned at `0.1.2`, streamed with a 64 KiB cap and SHA-256 verification. First use still downloads Pyodide/scikit-learn assets from the disclosed CDN; this branch does not claim offline-first runtime availability.

## Validation evidence

- `python -m pytest -q backend/tests/test_ml_core_kmeans.py backend/tests/test_clustering_router.py` with `packages/ml-core/src` and `backend` on `PYTHONPATH`: 5 passed. Confirms partition/grid parity with the pre-extraction seeded estimator using ARI, metrics, standardized coordinates, and malformed-input checks.
- Full native suite `python -m pytest -q backend/tests` with the extracted package source on `PYTHONPATH`: 77 passed, 1 skipped in 76.21 seconds on Python 3.13, with one benign joblib Windows physical-core warning. The route assertion also checks that the scaling badge metadata reports the actual always-on StandardScaler step.
- The same command with the built `confluence_ml_core-0.1.2` wheel on `PYTHONPATH`: 5 passed, verifying zipimport of the delivered wheel in native Python 3.13. One benign joblib physical-core detection warning was emitted.
- `npm run test:local-kmeans-worker`: 3 passed. A VM harness verifies allowlisted request validation, the shared-core dispatch shape, wheel checksum path and clustering response envelope; it mocks Pyodide and does not execute Python in WASM. It also verifies that K-Means loads only scikit-learn and the logistic preview still loads scikit-image for contours.
- `node --check public/workers/ml-core.worker.js`, `node --check scripts/test-local-kmeans-worker.cjs`, and `git diff --check`: exit 0.

Pyodide/browser numerical parity, Next.js typecheck/build, IndexedDB behavior for clustering, accessibility, and cross-browser cancellation remain unverified. The local action does not change the existing server path or support elbow evaluation.
