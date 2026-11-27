# Confluence P0 baseline

**Audit date:** 2026-11-27 (Asia/Calcutta)
**Branch / HEAD:** `feature/frontend-work` / `e01c0c9`
**Specification:** [`UPDATE.md`](../../UPDATE.md), read in full
**Purpose:** observed repository and environment facts for P0. This is not a claim that the target architecture or future labs exist.

## Scope and method

Read the master specification, README, architecture/API/backend/deployment documentation, manifests, CI, Docker Compose, environment example, frontend routes and app shell, backend entry point/routers/algorithms/dataset registry/loaders, and the existing test inventory. Searched for environment access, upload paths, network/provider calls, security-sensitive APIs, unfinished markers, and routes. Ran the available test/lint/typecheck/build commands. Read-only GitHub connector searches found no accessible issues or pull requests for `mahirmlk/Confluence`; local Git history and branch state were inspected. No repository-local `AGENTS.md` was found.

The user-owned untracked `UPDATE.md` and `docs/backend.md` were preserved. No existing files were reset or discarded. Work is on the already existing `feature/frontend-work` branch; `HEAD` is also local `main` and is one commit ahead of `origin/main`. No new branch was made because the working checkout contains user-owned untracked files and the current branch already contains the baseline commit.

Browser screenshot/interaction evidence is **not captured**: the local Next server reports ready, but both the in-app browser and Edge extension time out opening `localhost:3000` / `127.0.0.1:3000`; shell HTTP requests to the local server also time out. This appears to be an execution-environment loopback restriction. Do not treat build output as a visual review. Retry screenshots and loading/error/mobile states in an environment where the browser can reach the local server.

## Observed architecture

| Area | Current repository evidence |
|---|---|
| Frontend | `frontend/`: Next.js 15.5.19, React 19, TypeScript 5, Tailwind 4, Radix UI, Zustand, TanStack Query, Framer Motion, Three.js/R3F, Axios. Routes present: `/`, `/app`, `/algorithms`, `/resources`, plus metadata/OG routes. The `/app` route is a client-side visualizer with current controls, canvases, comparison, training, explanation and tool components. |
| Compute/API | `backend/app/main.py` assembles FastAPI routers. Current HTTP/WS routes serve scientific computation, datasets, uploads, training streams, explanations, comparisons, tools, presence and health. The frontend API client calls `NEXT_PUBLIC_API_URL` (defaults to `http://localhost:8000`) and derives WebSocket URLs from it. No local scientific compute worker or Hono API is present. |
| Python algorithms | Real scikit-learn wrappers: 15 classification + 13 regression + 5 clustering + 5 dimensional-reduction choices = 38 catalog entries. `backend/app/grid.py` uses NumPy meshgrid and scikit-image contour extraction. `backend/app/algorithms/metrics.py`, `datasets.py`, `generators/`, `explainers/`, `pipeline.py` and training/streaming/compare routers contain reusable numerical and experiment logic mixed with HTTP/runtime concerns. |
| Datasets | FastAPI startup registers 25 `DatasetEntry` records. Data includes sklearn datasets, generated synthetic datasets and packaged CSVs in raw/preprocessed folders. Some public dataset metadata includes short license labels, but source URLs, revision/hash and per-file attribution are not consistently present. Do not carry Kaggle-sourced CSVs into a new public asset bundle until redistribution terms are verified. |
| Persistence/cache | Redis is optional for prediction cache, presence and LLM throttling; process memory fallbacks are used. Upload and custom dataset arrays live in a process-global in-memory dict with TTL/cap. There is no D1/R2, Dexie/IndexedDB, OPFS, immutable run store or account/sync implementation. |
| Deployment | Docker Compose runs Next, FastAPI and Redis. Backend Dockerfile uses Python 3.11 slim, non-root user and health check; frontend Dockerfile exists. `.env.example` documents current FastAPI/Redis/provider/frontend settings. No Hono/Workers/Wrangler/D1/R2 or Vercel config was found in the tracked project files. Current docs refer to a production API configured by environment; deployed service state was not verified. |
| Tests/CI | Backend tests cover API routes, datasets, upload validation, cache, metrics, hardening, presence and WebSocket streaming. CI now installs `requirements-dev.txt` and runs pytest alongside frontend lint/typecheck/build; remote Actions has not yet been verified. No frontend unit/E2E/browser visual tests are present. |
| Runtime/locks | `.nvmrc` pins Node 20; `.python-version` pins Python 3.11. Frontend has `package-lock.json`; backend has pinned requirements files. The checked-in backend `.venv` has runtime dependencies but lacks pytest. System Python used for baseline tests is 3.13.5 with NumPy 2.2.1 and scikit-learn 1.6.1, so the successful test run is not evidence on the pinned Python 3.11 runtime. |

### Current request/resource bounds observed in schemas and code

- Visualization resolution: 1–200; generated sample count: 10–5,000; common noise parameter: 0–5.
- CSV: 10 MiB bounded file read and 10,000 data-row caps; a proxy/request-body cap is still needed before multipart parsing. Column mapping permits up to 10 features.
- User-authored point dataset: 2–500 points, 2 dimensions per point (validated after request parsing); cluster count is clamped to 2–50 in the clustering algorithm.
- HTTP rate limiter: 60 requests per minute per client IP in process memory; WebSocket paths are bypassed. Separate assistant limit defaults to 20/minute per IP + user-agent hash, with a process-memory fallback.
- Default/current models are classical sklearn estimators, not downloadable LLMs. No local model artifact or browser inference limit is configured because those runtimes are not implemented.
- Browser support and mobile capability matrix: **not established**. Node/Python versions are pinned, but runtime browser/device evidence was not available in this audit environment.

## Baseline command evidence

Commands ran from the checked-in workspace. The full backend suite was run with the available system Python 3.13.5 because `backend/.venv` did not contain pytest.

| Command | Result |
|---|---|
| `backend/.venv/Scripts/python.exe -m pytest -q` | Exit 1: `No module named pytest`. |
| `python -m pytest -q` from `backend/` before changes | Exit 0: **59 passed, 1 skipped**, 1 joblib physical-core detection warning, 70.52 s. |
| `npm run lint` from `frontend/` | Exit 0. Next reports `next lint` deprecation, workspace root inferred as `C:\Users\DELL` due a parent lockfile, and 3 source warnings (2 hook dependency warnings in `HeatmapCanvas.tsx`, unused `systemOk` in `Footer.tsx`). |
| `npm run typecheck` from `frontend/` | Exit 0 when run separately. A later concurrent invocation raced `next build` while `.next/types` was regenerated and failed with missing generated type files; rerun sequentially for final evidence. |
| `npm run build` from `frontend/` before font change | Exit 1: `next/font` could not fetch Geist, Geist Mono, Inter or Inter Tight from `fonts.googleapis.com` in the restricted network. |
| `npm run build` after removing that external build dependency | Production build compiled, lint/type validation and static generation completed; final command exited 0. Routes included `/`, `/app`, `/algorithms`, `/resources`; `/app` First Load JS was reported as 435 kB. Next still warned about parent/child lockfile workspace-root inference. |
| Browser preview / local HTTP | Not verified: browser and PowerShell local HTTP requests timed out even though the dev server logged ready. See method note above. |
| GitHub issue/PR history | GitHub connector returned no accessible issue or pull request matches for this repository. This is not evidence that no historical private/archived discussions exist. |

The metric changes were followed by an initial targeted run of `python -m pytest tests/test_metrics.py tests/test_classification_router.py -q`: **12 passed**. A later focused regression run covering metrics, classification endpoints, upload and hardening passed **34 tests** after the P0 follow-up fixes. Final full-suite and frontend command results are recorded below once complete.

## P0 scientific findings

1. **Fixed in this P0 working tree: classification metrics could report training-set scores after cross-validation failed.** In `backend/app/algorithms/metrics.py`, a `ValueError` from `cross_val_predict` previously triggered model fitting and scoring on the same samples. That is leakage presented as evaluation. The code now uses seeded stratified folds, limits folds to the smallest class count, rejects classes with fewer than two samples, and does not replace held-out metrics with training metrics. Added regression tests that assert the CV error propagates.
2. **Fixed in this P0 working tree: multiclass ROC called a binary-only scikit-learn API with unsupported arguments.** It now computes a micro-averaged one-vs-rest curve by binarizing labels and reports `average: micro`; the existing ROC chart names this averaging mode. Added a 3-class fixture assertion for curve shape and confusion-matrix sample totals.
3. **Fixed in this P0 working tree: regression metric failure could also silently fall back to in-sample predictions.** The fallback was removed; metrics now use seeded shuffled 5-fold predictions and propagate CV errors. Added a regression test that guards against returning train scores on CV failure.
4. **Still requires audit/follow-up:** preprocessing and PCA are fitted to the full visualization dataset in `backend/app/pipeline.py` and `backend/app/algorithms/dim_reduction.py`. Current ML boundary display is a projected visualization-space model, not necessarily an original feature-space model. Preserve and make this distinction explicit; evaluation pipelines must fit transforms inside folds.
5. **Still requires audit/follow-up:** binary and multiclass probability semantics, model class mapping, calibration, DBSCAN noise treatment, cluster label stability, random-seed guarantees, t-SNE/UMAP display meaning, and unsupported package behavior need a complete algorithm-by-algorithm numerical fixture inventory before Pyodide parity is accepted.
6. **Fixed in this P0 working tree:** algorithm recommendations no longer present hand-authored heuristic weights as confidence percentages. The compatibility field remains nullable and is returned as `null`; the UI labels recommendations as “Rule of thumb.”
7. **Fixed in this P0 working tree:** spiral and XOR generators now return the requested sample count when it is not divisible by the number of classes/quadrants; uneven remainders are assigned deterministically. Added 101-sample parity tests for both generator implementations.
8. **Fixed in this P0 working tree:** classification cross-validation now uses seeded stratified folds and rejects insufficient class support. Classification learning-curve prefixes are built in deterministic stratified order and evaluated with stratified folds, avoiding class-block ordering bias. Added a spiral learning-curve regression test.
9. **Fixed in this P0 working tree:** metric explanations use stratified held-out predictions and propagate insufficient-support/CV failures; the route no longer falls back to train-set scoring. Tree and linear prediction explanations map to the model's class labels, including binary linear sign orientation. Tree class proportions are converted back to sample counts so newer scikit-learn releases do not display all-zero counts.
10. **Fixed in this P0 working tree:** hyperparameter comparison, algorithm race, and benchmark classification splits use deterministic stratification to keep class proportions represented in both partitions.

## Security, privacy and data findings

- The current API has no user authentication/tenancy. It is an openly callable compute API by design as currently documented. The global HTTP limiter is fixed-window process memory (60 requests/minute per client IP); `/ws/` paths bypass it. This is not a cross-instance quota or cost boundary.
- CSV upload reads at most 10 MiB + 1 byte and rejects overflow. Multipart parsing still needs an upstream request-body cap. The upload store remains process-global, and upload IDs have no authenticated owner binding.
- The optional assistant requires request-level `allow_provider: true`; the UI discloses that the question and selected algorithm/dataset context are sent. Provider rate limits remain process-local and there is no shared spend budget or kill switch.
- `NEXT_PUBLIC_GA_MEASUREMENT_ID` can activate production Google Analytics. It is blank in the checked-in environment example; opt-in/privacy behavior was not verified.
- `next.config.ts` sets CSP, but includes `unsafe-inline` and `unsafe-eval` in `script-src`. Review before expanding model/tool surfaces; no exploit was confirmed in this pass. Existing JSON-LD uses `dangerouslySetInnerHTML`; inspect every source for trust/sanitization before accepting dynamic content.
- Dataset metadata has license strings but lacks systematic upstream URLs/revisions/hashes. Several bundled records are tagged as Kaggle sources. Do not redistribute/license them in R2 or a new published asset manifest until verified.
- `.env.example` contains no API key value, but Docker Compose includes a development Redis password fallback. Keep it strictly development-only and never reuse it in deployment secrets.
- Docker build contexts exclude environment files and the backend image runs as `appuser`. CI does not yet pin Actions by commit SHA, narrow workflow token permissions, run dependency/secret scans, or use a backend lockfile.
- No production auth, account sync, R2 artifact authorization, optional provider budget/kill switch, gallery publication or agent tool execution exists. Those capabilities remain unavailable until their own security gates are met.

## P0 gate and remaining evidence

- [x] Repository, manifests, routes, algorithms, datasets, dependencies, deployment descriptors, tests, CI and local Git history inspected.
- [x] Baseline native pytest, frontend lint/typecheck/build attempted; deviations and results recorded.
- [x] Initial high-impact metric leakage/multiclass failures corrected in the working tree with focused regression coverage.
- [x] Run final backend suite and sequential frontend lint → typecheck → build after all changes; results are recorded in the final validation table below.
- [ ] Add a Python 3.11 + pytest dev setup verification; backend `.venv` is missing pytest.
- [ ] Capture actual browser screenshots and interaction/network traces, including mobile and loading/error/empty states; local browser access is blocked in this runtime.
- [ ] Complete fold/split, dataset-license and per-algorithm numerical audits before P1 extraction.
- [ ] Verify the final CI test workflow on GitHub Actions or an equivalent Python 3.11 environment.

## Final P0 working-tree validation (2026-11-27)

| Command | Result |
|---|---|
| `python -m pytest tests/test_metrics.py tests/test_classification_endpoints.py tests/test_datasets_upload.py tests/test_hardening.py -q` from `backend/` | Exit 0: **35 passed**. |
| `python -m pytest -q` from `backend/` | Exit 0: **71 passed, 1 skipped**, 1 joblib Windows physical-core detection warning; Python 3.13.5, not the pinned Python 3.11 runtime. |
| `npm run lint` from `frontend/` after P0 changes | Exit 0; `next lint` deprecation notice and 3 source warnings (2 `HeatmapCanvas.tsx` hook dependency warnings, 1 unused `systemOk` in `Footer.tsx`). |
| `npm run typecheck` from `frontend/` after P0 changes | Exit 0. |
| `npm run build` from `frontend/` after P0 changes | Exit 0; compiled and generated all 12 static pages. `/app` First Load JS: 435 kB. Lint/build surfaced the same 3 source warnings. |
| `git diff --check` | Exit 0; Git emitted only line-ending conversion notices for modified files. |

The checks establish a passing working-tree baseline, not completion of P0. Still open: pinned Python 3.11 evidence, interactive browser/mobile/accessibility review, per-dataset source/license verification, remaining numerical audit, and remote CI run. No test or build result demonstrates that the target Pyodide/Hono/local-first architecture or the nine new labs exist.\n