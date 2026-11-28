# Confluence implementation status

**Last updated:** 2026-11-28
**Current phase:** P0 closeout + P1 — Platform / initial ML slice
**Branch:** `feature/frontend-work` (based on `e01c0c9`, the original local `main` HEAD)
**P0 implementation commit:** `1ed1675` (`fix: establish Confluence P0 scientific and privacy baseline`)
**P0 status-ledger commit:** `59371d0` (`docs: record P0 implementation commit in status`)
**P1 initial extraction commit:** `684390f` (`feat: extract initial local ML core slice`)
**P1 local preview commit:** `421e25f` (`feat: add limited Pyodide local preview`)
**P1 parity/security correction commit:** `9c2cd50` (`fix: align local preview with legacy pipeline`)
**Specification:** [`UPDATE.md`](../../UPDATE.md)
**Status vocabulary:** `planned`, `in-progress`, `verified`, `deferred`, `blocked`. `Verified` means the stated evidence was observed, not that the entire requirement group is complete.

## Current implementation summary

- Existing application: functional Next.js frontend + FastAPI/scikit-learn backend; production browser behavior has not yet been manually verified in this environment.
- Current scope in code: 38 algorithm entries, 25 registered datasets, classical ML visualizer, training/comparison/explanation/tools and related REST/WebSocket APIs.
- P0 work in this branch: removed build-time Google Fonts fetching; corrected silent in-sample metric fallbacks; fixed multiclass ROC, stratification, uneven generator sample counts and class-label explanations; removed unsupported recommendation confidence percentages; bounded upload reads; made remote assistant calls require explicit per-request consent; updated CI to execute pytest; corrected stale security guidance; added regression coverage and audit/ADR records.
- P1 work in progress: extracted deterministic blobs + logistic-regression, Gaussian Naive Bayes, and decision-tree probability-grid slices, K-Means fitting/grid prediction, and NumPy meshgrid/bounds into `packages/ml-core`; legacy backend adapters delegate to the reused helpers. Local Pyodide previews cover these classifier and clustering paths on generated blobs, with immutable snapshots for the three classifiers. The API-backed app remains intact and real browser parity is unverified.
- Infrastructure retirement: **not started**. FastAPI, Redis, Docker and routes remain in the repository.
- No claim is made that the nine new labs, broad Hono/D1/R2 persistence, general Pyodide coverage, or infrastructure retirement is complete. Pyodide remains an explicitly limited four-path preview tracked below.

## Requirement matrix

| Requirement ID | Status | Current evidence / work | Remaining work / gate |
|---|---|---|---|
| P0 | in-progress | Repository/architecture audit and baseline/ADR/status docs; P0 full suite 71 passed/1 skipped, integrated post-extraction suite 74 passed/1 skipped on Python 3.13; frontend lint/typecheck/build exit 0. | Python 3.11 evidence, browser screenshots/network traces, dataset license audit, remaining numerical/security review. |
| UX-01 | planned | Existing `/app` shell and controls inspected. | Shared lab shell, resizable/collapsible panels, command palette, mobile inspector and preferences; regression journeys. |
| UX-02 | planned | Current UI has no audience mode switcher. | Learn/Explore/Research modes preserving experiment state and visible caveats. |
| VIS-01 | planned | Existing algorithm encyclopedia/explanations exist; no typed lesson contract audited/implemented. | Every shipped module needs context, intuition, interaction, steps, math, measured evidence, professional inspection, challenge, references. |
| VIS-02 | planned | Existing live backend output; no common provenance badge/contract. | Live/simulation/replay/illustration mode and source/timestamp/run evidence. |
| VIS-03 | planned | Existing Canvas/Three.js interactions; browser evidence unavailable. | Accessible linked views, truthful playback, stale-job cancellation, reduced motion and keyboard/touch alternatives. |
| VIS-04 | planned | Existing chart/canvas/metric components inspected. | Shared composable visualization primitives, data contracts and visual regression gallery. |
| CORE-01 | planned | KNN snapshot validation and comparison reuse the existing guest run store; broader local project, lineage and export work remains. | Guest local projects, immutable snapshots, branch/compare/replay, lineage and exports. |
| CORE-02 | in-progress | 25 dataset entries, upload, synthetic generation, metadata and sample views exist. | Dataset Studio schema/modality/license/hash/split/leakage, safe local upload and derived-data deletion. |
| CORE-03 | in-progress | Held-out metrics have no training fallback; stratified CV, learning-curve and comparison splits; micro-averaged multiclass ROC; class labels and tree counts mapped correctly in explanations; KMeans grid uses estimator predictions and other clustering grid methods are identified as nearest-neighbor surrogates. Recommendation heuristics no longer present fake confidence. Regression coverage added. | Verify preprocessing/split validity, calibration, seeds, DBSCAN noise semantics, and all numerical assumptions. |
| MATH-01 | deferred | No foundations lab identified. | Implement progressive foundations modules and checked linked numerical examples. |
| ML-01 | in-progress | Branches `codex/p1-local-tree` and `codex/p1-local-knn` reuse extracted sklearn DecisionTreeClassifier and default KNeighborsClassifier implementations through the backend adapter and fixed Pyodide worker; inherited local slices cover logistic regression, GaussianNB, KNN and K-Means on synthetic blobs. | Integrate/review branches, establish actual Pyodide/browser numerical tolerance, extract additional algorithms and datasets, add leakage-safe pipelines and faithful notebook export. |
| ML-02 | in-progress | Existing prediction/metric/learning explainers and Wrong Prediction Explorer inspected. Removed heuristic recommendation confidence percentages; corrected class mapping for tree/linear explanations. | Implement attribution/calibration/fairness/drift with validated methods and caveats. |
| ML-03 | in-progress | Existing metrics/CV/learning curves now use held-out stratified predictions and do not silently substitute training scores. | Leakage-safe transform pipelines, search/bias-variance/advanced metrics, fixtures across algorithms. |
| ML-04 | deferred | No anomaly/forecasting module identified. | Add bounded, useful anomaly and forecast labs with appropriate splits. |
| DL-01 | deferred | No TensorFlow.js training engine found. | Real bounded TF.js local network builder/training/inspection and resource controls. |
| DL-02 | deferred | No first-principles autodiff inspector found. | Verified forward/backward/loss/activation examples and numerical checks. |
| DL-03 | deferred | No DL optimizer lab found. | Matched, measured optimizer/generalization experiments. |
| DL-04 | deferred | No DL representation debugger found. | Activations/gradients/checkpoints, limits, export and supported sequence lessons. |
| LLM-01 | deferred | No tokenizer/embedding lab found. | Real pinned tokenizer, BPE, embedding and positional encoding. |
| LLM-02 | deferred | No transformer microscope found. | Instrumented actual computations and honest internal-tensor availability. |
| LLM-03 | deferred | Existing optional assistant only; no tokenizer/generation inspection. | Local token generation, sampling/context controls and exact observable outputs. |
| LLM-04 | deferred | No inference efficiency lab found. | Bounded model downloads, KV/cache/memory and measured or labeled efficiency comparisons. |
| LLM-05 | deferred | No local interpretability/post-training run found. | Supported interventions, LoRA math, SFT/DPO and limited training/replay. |
| RAG-01 | deferred | No ingestion/chunking/embedding pipeline found. | Safe local parsing, stable offsets, real chunking and embedding provenance. |
| RAG-02 | deferred | No local retrieval/index inspector found. | Exact/sparse/hybrid search and measured recall/latency. |
| RAG-03 | deferred | No context engineering or graph retrieval feature found. | Budgeted context assembly, source-backed graph and truthful extraction limits. |
| RAG-04 | deferred | No retrieval/generation evaluator found. | Retrieval-only path, citations, stage-separated failures and evaluation. |
| AGENT-01 | deferred | No workflow execution engine found. | Typed bounded state machine and safe templates. |
| AGENT-02 | deferred | Existing WebSocket training/streaming only; no agent trace. | Observable real event traces, replay, redaction and cancellation. |
| AGENT-03 | deferred | No MCP/guardrail implementation found. | Sandboxed protocol lesson, policy enforcement and approval tests. |
| AGENT-04 | deferred | No reliability/evaluation suite found. | Bounded retry/failure injection and fixed-suite evaluation. |
| CV-01 | deferred | Existing sklearn digits dataset only; no computer vision lab. | Safe image path, convolution/CNN, detection/segmentation and multimodal modules. |
| RL-01 | deferred | No RL runtime found. | Seeded gridworld/MDP, checked Bellman/TD math and bounded algorithm paths. |
| GEN-01 | deferred | No generative lab found. | Real toy autoencoder/VAE/GAN/diffusion/flow compute or authentic labeled replay. |
| EVAL-01 | planned | Current ML metrics and comparison endpoints only. | Versioned suites, per-case results, coverage, domains, regression gates and report export. |
| AUTOPSY-01 | planned | Existing `WrongPredictionExplorer` is a starting point. | Shared cross-domain case evidence; observation/hypothesis/proposed-test separation. |
| COPILOT-01 | planned | Existing assistant supports local templates and a configured remote provider; request-level consent is now required for provider calls. It is not grounded in immutable run evidence and has no shared budget, kill switch, actions or evaluation. | Deterministic grounding first, shared provider budget, explicit action workflows and eval; core stays offline. |
| PAPER-01 | deferred | No interactive paper pages found. | Reviewed paper content, primary citations and validated presets. |
| LEARN-01 | planned | Existing `/resources` and educational content are present. | Native concept paths/challenges with computed grading and local progress. |
| GALLERY-01 | deferred | No experiment publishing/gallery found. | Wait for private run model and complete security/redaction/moderation review. |
| ARCH-01 | in-progress | Approved target architecture documented in ADR-001; current deployment remains Next + FastAPI + Redis. | Local engines and Hono/Workers foundation, runtime/cost/browser validation. |
| MIG-01 | in-progress | Native extraction includes GaussianNB, seeded decision-tree and default-semantics KNN probability-grid fitting alongside logistic regression, K-Means and shared geometry. Branch `codex/p1-local-tree` serves a 6.4 KB versioned pure-Python 0.1.4 wheel for the local worker and has native estimator parity/import-audit evidence. Branch `codex/p1-local-knn` adds a 6.5 KB 0.1.5 wheel with KNeighborsClassifier grid parity. | Integrate/review branches, reproducible standards-based wheel build, actual Pyodide/runtime parity and package-size measurements; remaining algorithms/datasets and route retirement gates. |
| ARCH-02 | in-progress | `LocalMlWorkerClient` provides request/progress/result/error/cancel; the fixed-command worker pins Pyodide 0.27.7 and allowlists logistic regression, GaussianNB, DecisionTreeClassifier, and K-Means over synthetic blobs, with lazy package imports and version/hash provenance. | Browser execution, offline/reload/cancel tests, accessible error handling, shared capability router and broader worker protocol. |
| ARCH-03 | planned | No Dexie/OPFS/local-first run store or sync outbox found. | Local storage, export/restore, conflict/deletion behavior and explicit sync. |
| ARCH-04 | planned | FastAPI is current production API; no Hono app found. | Bounded Hono API, auth/schema/origin/budget controls and integration tests. |
| ARCH-05 | planned | Existing WebSockets implement training/streaming; no versioned worker event contract. | Versioned event lifecycle, sequence/stale handling and worker cancellation. |
| COMPUTE-01 | in-progress | Existing API-backed computation remains the default. Explicit local preview invokes extracted Python through a worker for logistic regression, GaussianNB, decision trees, KNN and K-Means on synthetic blobs; computed probabilities/contours or estimator-predicted clusters include runtime/hash provenance. The four classifier paths support immutable local snapshots, including bounded KNN parameter validation. | Browser runtime/parity and privacy/network trace; remaining algorithms/labs and offline availability remain unimplemented. |
| SEC-01 | in-progress | Upload read bound and provider consent implemented with tests; corrected `SECURITY.md`; Docker/CI supply-chain findings recorded. | Tenant-bound artifacts, request body limits, shared quotas/budgets, secret/dependency scanning, CSP, threat-model test coverage. |
| OPS-01 | planned | Docker and health check exist; no new serverless runbooks/metrics. | Browser/device performance, recovery, deployment and rollback evidence. |
| COST-01 | planned | Optional Redis and current hosted API exist; no lab compute budgets. | Local routing, caches, batching, caps, measured cost/accounting, provider budget and kill switch. |
| QA-01 | in-progress | Latest full backend suite with extracted package source on `PYTHONPATH`: **75 passed, 1 skipped** on system Python 3.13 (1 Windows joblib core-detection warning); frontend lint/typecheck/build exit 0; CI now runs pytest. | Verify clean package installation and full updated suite under Python 3.11; Pyodide browser parity, UI/E2E/accessibility/performance/security tests. |
| WORK-01 | in-progress | Current feature branch and user-owned untracked files preserved; no commit/deploy/publish. | Small commits/PRs, exact validation, review and rollback plan per phase. |
| PRODUCT-01 | planned | Existing open-source repo and community resources inspected. | Preserve core, opt-in privacy-safe signals only if approved, no billing or unapproved spend. |

## Phase work ledger

| Slice | Requirement IDs | Status | Test / evidence | Decision / remaining work |
|---|---|---|---|---|
| P0 repository and architecture inventory | P0, ARCH-01, MIG-01 | verified | File/route/dependency/registry/test/CI/Git audit; see `BASELINE.md`. | Browser screenshots and source deployment state unavailable; continue evidence collection. |
| Offline-safe frontend font initialization | OPS-01, COST-01 | in-progress | `npm run build` exit 0; 12 static pages generated without Google Fonts access. | Replaced `next/font/google` compile fetch with system font stacks in CSS; verify visual typography once browser access works. |
| Held-out metrics and multiclass ROC correctness | CORE-03, ML-03, QA-01 | in-progress | Focused suite: 35 passed. Full backend suite: 71 passed, 1 skipped, 1 joblib Windows-core warning. Stratified CV, no in-sample fallback, micro-average named in ROC chart, and uneven generator sizes covered. | Run on pinned Python 3.11; broaden dataset/model fixtures and inspect calibration, transforms and clustering. |
| Recommendation evidence semantics | CORE-03, ML-02 | in-progress | Numeric heuristic confidence removed from responses/UI; tests assert compatibility field is `null`; included in full suite. | Recommendations remain heuristics and must not imply measured performance. |
| Backend CI executes pytest | QA-01 | in-progress | Workflow installs `requirements-dev.txt` and runs `python -m pytest -q`; local full suite passes on Python 3.13. | Confirm green in pinned Python 3.11 Actions environment. |
| Frontend validation | QA-01, OPS-01 | in-progress | Latest `npm run lint`, `npm run typecheck`, and `npm run build` each exit 0; build generated 12 static pages and `/app` First Load JS is 437 kB. Lint/build report 3 existing source warnings; `next lint` is deprecated. | Resolve warnings, replace deprecated lint command, capture browser/mobile/accessibility evidence. |
| Scientific dataset/evaluation fixes | CORE-03, ML-03, QA-01 | in-progress | Focused P0 command: 35 passed. Latest full backend command with `packages/ml-core/src` on `PYTHONPATH`: 74 passed, 1 skipped, 1 joblib Windows-core warning on Python 3.13. | Expand fixtures to all dataset/model combinations and verify on Python 3.11 before extraction. |
| Clustering grid semantics | CORE-03, ML-02, VIS-03 | in-progress | KMeans grid now uses estimator `predict()`. Other methods identify the 5-NN extrapolation surrogate and DBSCAN noise-label behavior in the metrics panel. `python -m pytest tests/test_clustering_router.py -q`: 3 passed; `npm run typecheck`, `npm run lint`, and `npm run build`: exit 0. | Add stronger algorithm-specific cluster/noise tests and describe projected-space meaning/accessibility in browser review. |
| Native ML core extraction pilot | MIG-01, ML-01, ARCH-02, QA-01 | in-progress | `python -c "import sys,runpy; sys.path.insert(0,r'packages/ml-core/src'); sys.argv=['pytest','-q']; runpy.run_module('pytest',run_name='__main__')"`: **74 passed, 1 skipped**, 1 joblib warning on the pre-parity implementation; Python 3.13. Local wheel build succeeded. `docker compose config --quiet`: exit 0. `npm run lint`, `npm run typecheck`, `npm run build`: exit 0. | Rerun the full suite after the pipeline parity fix. Clean Python package installation and image build could not be verified because PyPI is blocked. Pyodide 0.27.7 advertises scikit-learn 1.6.1 and scikit-image 0.25.0, matching backend pins; NumPy 2.0.2/SciPy 1.14.1 differ from native NumPy 2.2.1/SciPy 1.15.0. A pinned package listing does not establish numerical compatibility. |
| Pyodide local preview pilot | MIG-01, ARCH-02, COMPUTE-01, SEC-01, COST-01 | in-progress | Commits `421e25f` + `9c2cd50`. Fixed-command `/workers/ml-core.worker.js`; same-origin, versioned pure-Python wheel at `/ml-core/v0.1.1/` with SHA-256 and streamed-size verification; strict request allowlist; 1,000 sample / 120 grid caps; double-standardization helper shared with the backend visualization pipeline; worker hard-cancel/progress and stale-run handling; worker-specific CSP isolates jsDelivr permission. UI discloses first-run runtime downloads. `node --check frontend/public/workers/ml-core.worker.js`: exit 0; `git diff --check`: exit 0; focused parity test: 4 passed; full Python suite: **75 passed, 1 skipped** on Python 3.13; `npm run typecheck` and `npm run build`: exit 0; build generated 12 static pages and `/app` First Load JS 437 kB. | Pyodide CDN/package load, browser numerical parity, private/offline operation and performance are **not verified**. In-app browser attempts at `127.0.0.1:3000/app` and `localhost:3000/app` timed out despite Next reporting Ready. Security review found no input-data exfiltration path, but third-party runtime assets remain a first-run network dependency. NumPy/SciPy runtime drift vs native versions still needs measured browser tolerance evidence. |
| Pyodide GaussianNB extraction slice | ML-01, MIG-01, ARCH-02, COMPUTE-01, CORE-01, CORE-03, QA-01 | in-progress | `codex/p1-local-naive-bayes` extends the reused Python core with existing `GaussianNB(var_smoothing)` fit/grid behavior; backend adapter delegates; fixed worker/UI support only synthetic binary blobs; GaussianNB snapshots are schema-validated and compare parameter/surface changes. Focused Python command `PYTHONPATH=packages/ml-core/src;backend python -m pytest backend/tests/test_ml_core_gaussian_nb.py backend/tests/test_ml_core_kmeans.py backend/tests/test_ml_core_slice.py -q`: **12 passed**, 1 existing Windows joblib core-detection warning on Python 3.13. `node --test frontend/scripts/test-local-kmeans-worker.cjs`: **4/4**; worker/test `node --check`: exit 0; a direct Node `--experimental-strip-types` snapshot/compare check passed; a 6.2 KB 0.1.3 wheel imported via zipimport and SHA-256 verified as `2695d916ef4c6932d25dcd7ff25fecb777c8d7b61f176cbab97ad99f26babf2b`. | `frontend/node_modules` is absent, so the existing TypeScript-transpile guest-workspace regression command, full TypeScript/build and accessibility are unverified. Wheel was assembled from the wheel specification after local PEP 517 wheel builds stalled/faulted; replace with a reproducible successful package build. Actual Pyodide loading/numeric parity and browser/network privacy traces remain unverified. |
| Pyodide GaussianNB extraction slice | ML-01, MIG-01, ARCH-02, COMPUTE-01, CORE-01, CORE-03, QA-01 | in-progress | `codex/p1-local-naive-bayes` extends the reused Python core with existing `GaussianNB(var_smoothing)` fit/grid behavior; backend adapter delegates; fixed worker/UI support only synthetic binary blobs; GaussianNB snapshots are schema-validated and compare parameter/surface changes. Focused Python command: **12 passed**, 1 existing Windows joblib core-detection warning on Python 3.13. `node --test frontend/scripts/test-local-kmeans-worker.cjs`: **4/4**; direct Node strip-types snapshot/compare passed; its 0.1.3 wheel imported via zipimport. | Browser parity, full TypeScript/build and accessibility unverified; PEP 517 wheel build was not successful. |
| Pyodide DecisionTree extraction slice | ML-01, MIG-01, ARCH-02, COMPUTE-01, CORE-01, CORE-03, QA-01 | in-progress | Branch `codex/p1-local-tree`, based on GaussianNB slice. Reuses the existing `DecisionTreeClassifier(max_depth, random_state=42)` and sanitized parameter behavior through shared core, backend adapter, Pyodide worker, local UI and snapshot compare. Python command `$env:PYTHONPATH='packages/ml-core/src;backend'; python -m pytest backend/tests/test_ml_core_decision_tree.py backend/tests/test_ml_core_gaussian_nb.py backend/tests/test_ml_core_kmeans.py backend/tests/test_ml_core_slice.py -q`: **15 passed**, 1 existing Windows joblib warning on Python 3.13. `node --test frontend/scripts/test-local-kmeans-worker.cjs`: **5/5**; JS syntax checks pass; direct Node strip-types guest snapshot/compare check passes; 0.1.4 wheel actual helper calculation via zipimport passes; SHA-256 `415ae5ad5f63fee75f40360d4d992918ff7631cf0675ac7dcfdd4cd46c52651c`. | Local `frontend/node_modules` unavailable, so TSX full typecheck/build and dependency-based workspace suite were not run. Wheel assembled per wheel layout after local PEP 517 builds stalled; replace with reproducible package build. Actual Pyodide and browser numeric parity/privacy/accessibility remain unverified. |
| Upload/provider boundary hardening | SEC-01, COST-01 | in-progress | Tests cover oversize CSV rejection and no provider call without explicit consent; provider mocked call requires consent. Frontend typecheck passes. | Add upstream body-size limits, shared provider quota/budget and authenticated ownership before hosted storage. |
| Browser trace/screenshot/mobile review | P0, UX-01, UX-02, VIS-03, QA-01 | blocked | Tried in-app browser and Edge extension at localhost; both timed out; shell loopback request also timed out. | Repeat when preview server is reachable from an interactive browser. |

## Active blockers and risks

1. Interactive browser evidence is blocked by local loopback access in the current execution environment.
2. Test dependencies are absent from `backend/.venv`; the successful baseline and latest full suite used Python 3.13 rather than pinned 3.11. CI must be the authoritative pinned-runtime run.
3. Python-to-Pyodide dependency support and package weight have not been measured; no extraction/retirement is safe yet.
4. Dataset upstream source/license and redistribution permissions remain incomplete for bundled Kaggle data.
5. Existing API has no identity/tenant model and fixed-window process-local rate limiting; not suitable as a secure persistence or paid-provider boundary.
6. Remaining scientific risks include preprocessing leakage in evaluation paths, numeric class mapping, calibration semantics, clustering assignment/noise, and hidden variability in stochastic algorithms.

## Phase roadmap

| Phase | Target requirement IDs | Exit condition |
|---|---|---|
| P0 — Discovery | P0, QA-01, CORE-03, SEC-01, MIG-01 | Final baseline/ADR/status, pinned-runtime tests, actual browser evidence or blocker, numerical/license/security blockers recorded and high correctness defects fixed. |
| P1 — Platform + initial ML | UX-01/02, VIS-01–04, CORE-01–03, ARCH-01–05, MIG-01, COMPUTE-01, COST-01, ML-01/02, EVAL-01, AUTOPSY-01 | Existing ML preserved; Python extraction/parity and local run-save-compare-replay/export; minimal Hono foundation; no FastAPI retirement before all gates. |
| P2 — Neural | MATH-01 core, DL-01–04, ML-03/04 | Real small local TF.js training and validated math/optimizer/evaluation. |
| P3 — Intelligence | LLM-01–04, RAG-01–04 | Real local/teaching transformer and retrieval paths with provenance/evaluation. |
| P4 — Systems | AGENT-01–04, full EVAL-01, COPILOT-01, LLM-05 | Safe bounded traces, eval and provider-off grounded Copilot. |
| P5 — Research/ecosystem | remaining MATH-01, CV-01, RL-01, GEN-01, PAPER-01, LEARN-01, GALLERY-01 | Each published module meets visual/technical contract; gallery security reviewed. |
| P6 — Hardening | remaining target requirements, OPS-01, SEC-01, QA-01, COST-01 | Verified production/accessibility/performance/security and rollback evidence; explicit owner decisions on any deferrals. |

## End-to-end journey tracking

| Journey ID | Status | Phase / evidence |
|---|---|---|
| J01 | in-progress | P0/P1. Existing KNN and comparison surfaces are present; browser interaction, linked explanation and share URL are unverified. |
| J02 | deferred | P2. Depends on MATH-01 + DL-01/02 live computation. |
| J03 | planned | P1. Depends on leakage-safe ML pipeline, immutable run comparison and notebook export. |
| J04 | deferred | P3. No tokenizer/attention/cache runtime exists. |
| J05 | deferred | P3. No local retrieval/chunk/citation evaluator exists. |
| J06 | deferred | P4. No bounded agent engine/trace exists. |
| J07 | deferred | P5. Vision, RL and generative labs do not exist. |
| J08 | planned | P1/P5. No immutable local run, fork or secure gallery exists. |
| J09 | planned | P1. Light/dark and mobile CSS exist; mode preservation, keyboard, reduced-motion and browser visual evidence remain unverified. |
| J10 | planned | P1/P4. Local worker cancellation and global provider budget are not implemented. |
| J11 | planned | P4. Current assistant is not grounded to immutable run evidence and has no confirmed action workflow. |
| J12 | deferred | P5. No interactive research page or scored challenge exists. |
| J13 | in-progress | P1. A one-path Pyodide preview exists; full local runtime coverage and offline operation are not verified. |
| J14 | planned | P1/P3. Device fallback and bounded local model behavior are not implemented. |
| J15 | deferred | P4. No hosted AI budget reservation or provider kill switch exists. |
| J16 | deferred | P1 cloud slice. No account, D1/R2 sync or cross-device conflict handling exists. |
| J17 | in-progress | P1. One Python path is extracted; stale result protection and worker termination are implemented. Pyodide parity and broader API-compatible extraction remain outstanding. |

| Pyodide KNN extraction slice | ML-01, MIG-01, ARCH-02, COMPUTE-01, CORE-01, CORE-03, QA-01, COST-01 | in-progress | Branch `codex/p1-local-knn` reuses existing `KNeighborsClassifier(n_neighbors=5)` defaults and standardization; binary surfaces use `predict_proba[:, 1]`, multiclass uses legacy argmax encoding. The backend adapter delegates to the extracted helper. Worker supports generated binary blobs, validates `1 <= k <= 30` and `k < n_samples`, and rejects `n_samples * resolution^2 * 2 > 15,000,000` before runtime download. Snapshots validate and compare `n_neighbors`. Focused backend tests: **19 passed** (includes exact sklearn parity); worker harness: **7/7**; direct Node strip-types snapshot/compare passed; worker syntax and `git diff --check` passed. Versioned 0.1.5 wheel: 6,460 bytes, SHA-256 `362413e8678cde239748357809d06e40090f8ead9c3fe429424d499f0bd061a3`; import via zipimport passed. | Browser/Pyodide numerical execution and accessibility review unavailable. Typecheck/build unavailable because `frontend/node_modules` is absent. Wheel was assembled from declared wheel layout after PEP 517 build stalled; successful reproducible standard package build remains outstanding. KNN is opt-in preview; API Run remains intact. |

## Update instructions

Update this file with requirement ID, status, implementation evidence, exact test command and exit result, architecture decisions, remaining work, and PR/commit reference for every slice. Do not mark an item verified based on a build or static route alone. Keep overall completion open until `UPDATE.md` §16 and required user journeys have evidence.\n
