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
- P1 work in progress: extracted the deterministic blobs + logistic-regression probability-grid slice and NumPy meshgrid/bounds into `packages/ml-core`; the legacy backend adapters delegate to it. Added a frozen fixture and import audit. A narrow Pyodide worker preview is wired for this one path; the existing API-backed app remains intact and the runtime has not yet passed a real browser parity run.
- Infrastructure retirement: **not started**. FastAPI, Redis, Docker and routes remain in the repository.
- No claim is made that any of the nine new labs, Hono/D1/R2, general Pyodide coverage or local-first persistence is implemented. Pyodide exists only as the explicitly limited one-path preview tracked below.

## Requirement matrix

| Requirement ID | Status | Current evidence / work | Remaining work / gate |
|---|---|---|---|
| P0 | in-progress | Repository/architecture audit and baseline/ADR/status docs; latest integrated full suite 75 passed/1 skipped on Python 3.13; frontend lint/typecheck/build exit 0. Static inventory of all 25 bundled registry datasets is recorded in [`DATASET_LICENSE_AUDIT.md`](DATASET_LICENSE_AUDIT.md). | Python 3.11 evidence, browser screenshots/network traces, exact upstream dataset license verification, remaining numerical/security review. |
| UX-01 | planned | Existing `/app` shell and controls inspected. | Shared lab shell, resizable/collapsible panels, command palette, mobile inspector and preferences; regression journeys. |
| UX-02 | planned | Current UI has no audience mode switcher. | Learn/Explore/Research modes preserving experiment state and visible caveats. |
| VIS-01 | planned | Existing algorithm encyclopedia/explanations exist; no typed lesson contract audited/implemented. | Every shipped module needs context, intuition, interaction, steps, math, measured evidence, professional inspection, challenge, references. |
| VIS-02 | planned | Existing live backend output; no common provenance badge/contract. | Live/simulation/replay/illustration mode and source/timestamp/run evidence. |
| VIS-03 | planned | Existing Canvas/Three.js interactions; browser evidence unavailable. | Accessible linked views, truthful playback, stale-job cancellation, reduced motion and keyboard/touch alternatives. |
| VIS-04 | planned | Existing chart/canvas/metric components inspected. | Shared composable visualization primitives, data contracts and visual regression gallery. |
| CORE-01 | in-progress | Isolated `codex/p1-local-workspace` branch adds bounded immutable IndexedDB snapshots, export/clear, replay and compatible comparison for the current local blobs/logistic preview (`ee0c525`). | Pending integration and browser IndexedDB verification; expand to projects, lineage, more run types and restore. |
| CORE-02 | in-progress | 25 dataset entries, upload, synthetic generation, metadata and sample views exist. Static audit records 12 scikit-learn `Public Domain` claims, 12 Kaggle `CC0` claims and one Kaggle `DbCL-1.0` claim; none includes sufficient source/license evidence. | Verify source URLs, uploader/publisher, exact version, original license, attribution, transformations, source and derived checksums before redistribution; Dataset Studio schema/modality/license/hash/split/leakage, safe local upload and derived-data deletion. |
| CORE-03 | in-progress | Held-out metrics have no training fallback; stratified CV, learning-curve and comparison splits; micro-averaged multiclass ROC; class labels and tree counts mapped correctly in explanations; KMeans grid uses estimator predictions and other clustering grid methods are identified as nearest-neighbor surrogates. Recommendation heuristics no longer present fake confidence. Regression coverage added. | Verify preprocessing/split validity, calibration, seeds, DBSCAN noise semantics, and all numerical assumptions. |
| MATH-01 | in-progress | Isolated `codex/p2-neural-lab` has checked forward/backprop and gradient agreement for a 2-H-1 tanh/sigmoid XOR model (`26f388f`); RL branch checks Bellman and TD updates (`31f6378`). | Pending review/integration; add broader numerical fixtures and foundational learning paths. |
| ML-01 | in-progress | First real extraction slice delegates existing deterministic blobs + logistic-regression probability-grid behavior to `packages/ml-core`. | Extract remaining algorithm and dataset paths, then migrate execution to a tested Pyodide worker; add leakage-safe pipelines and faithful notebook export. |
| ML-02 | in-progress | Existing prediction/metric/learning explainers and Wrong Prediction Explorer inspected. Removed heuristic recommendation confidence percentages; corrected class mapping for tree/linear explanations. | Implement attribution/calibration/fairness/drift with validated methods and caveats. |
| ML-03 | in-progress | Existing metrics/CV/learning curves now use held-out stratified predictions and do not silently substitute training scores. | Leakage-safe transform pipelines, search/bias-variance/advanced metrics, fixtures across algorithms. |
| ML-04 | deferred | No anomaly/forecasting module identified. | Add bounded, useful anomaly and forecast labs with appropriate splits. |
| DL-01 | in-progress | `codex/p2-neural-lab` adds real bounded TensorFlow.js CPU XOR training in a worker, held-out metrics and model-derived surface; focused suite 5/5 and production build/typecheck pass (`26f388f`). | Pending integration/browser worker validation; more starter data, checkpoints and device coverage remain. |
| DL-02 | in-progress | Neural slice exposes actual 2-H-1 forward values, BCE and chain-rule gradients; norms compared with TensorFlow.js autodiff in focused tests. | Pending review/integration; finite-difference and wider architecture checks remain. |
| DL-03 | in-progress | Neural slice supports measured Adam/SGD training and train/validation curves on fixed-seed data. | Pending integration; matched multi-seed optimizer/generalization studies remain. |
| DL-04 | deferred | No DL representation debugger found. | Activations/gradients/checkpoints, limits, export and supported sequence lessons. |
| LLM-01 | in-progress | Isolated `codex/p3-tokenizer-lab` provides deterministic byte-level BPE, real token IDs/UTF-16 source spans, corpus-derived context-count vectors/cosines, sinusoidal position values and RoPE (`0155bce`); focused core tests 7/7. | Pending review/integration; tokenizer corpus provenance, browser/build validation, larger corpora and additional embedding methods remain. |
| LLM-02 | in-progress | Isolated `codex/p3-transformer-microscope` computes a fixed-weight 1-block, 2-head causal forward pass with actual Q/K/V, masked attention, residual/LayerNorm/MLP stages and logits (`4452bd1`); focused tests 6/6. | Pending review/integration; fixture is not pretrained, browser validation and multi-layer/model inspection remain. |
| LLM-03 | deferred | Existing optional assistant only; no tokenizer/generation inspection. | Local token generation, sampling/context controls and exact observable outputs. |
| LLM-04 | deferred | No inference efficiency lab found. | Bounded model downloads, KV/cache/memory and measured or labeled efficiency comparisons. |
| LLM-05 | deferred | No local interpretability/post-training run found. | Supported interventions, LoRA math, SFT/DPO and limited training/replay. |
| RAG-01 | in-progress | `codex/p3-rag-lab` implements actual fixed-character chunking with source offsets (`82726c9`). | Pending integration; safe parsing and embedding provenance remain. |
| RAG-02 | in-progress | Same branch implements exact BM25 retrieval with term contribution evidence and best passage per source. | Pending integration; hybrid/embedding retrieval and latency comparisons remain. |
| RAG-03 | planned | No context engineering or graph retrieval feature found. | Budgeted context assembly, source-backed graph and truthful extraction limits. |
| RAG-04 | in-progress | Same branch scores fixed relevance-labeled queries with Precision@k, Recall@k, MRR and nDCG; custom queries make no unsupported quality claim. | Pending integration; generation evaluation and wider corpus coverage remain. |
| AGENT-01 | in-progress | `codex/p4-agent-trace` adds a bounded fixed local lookup workflow with strict input/step/depth contracts (`c991456`). | Pending integration; editable graphs and safe-template breadth remain. |
| AGENT-02 | in-progress | Same branch records actual local step inputs/outputs/status/timing, supports worker cancellation, and replays stored trace without rerunning. | Pending integration; persistent trace redaction, reliability evaluations and browser checks remain. |
| AGENT-03 | deferred | No MCP/guardrail implementation found. | Sandboxed protocol lesson, policy enforcement and approval tests. |
| AGENT-04 | deferred | No reliability/evaluation suite found. | Bounded retry/failure injection and fixed-suite evaluation. |
| CV-01 | deferred | Existing sklearn digits dataset only; no computer vision lab. | Safe image path, convolution/CNN, detection/segmentation and multimodal modules. |
| RL-01 | in-progress | `codex/p5-rl-lab` adds a seeded stochastic gridworld MDP, value iteration, Q-learning/SARSA and bounded greedy evaluation/comparison (`31f6378`); 9 focused numerical/invariant tests pass. | Pending integration/build/browser review; DQN/PPO remain future scope. |
| GEN-01 | deferred | No generative lab found. | Real toy autoencoder/VAE/GAN/diffusion/flow compute or authentic labeled replay. |
| EVAL-01 | planned | Current ML metrics and comparison endpoints only. | Versioned suites, per-case results, coverage, domains, regression gates and report export. |
| AUTOPSY-01 | planned | Existing `WrongPredictionExplorer` is a starting point. | Shared cross-domain case evidence; observation/hypothesis/proposed-test separation. |
| COPILOT-01 | planned | Existing assistant supports local templates and a configured remote provider; request-level consent is now required for provider calls. It is not grounded in immutable run evidence and has no shared budget, kill switch, actions or evaluation. | Deterministic grounding first, shared provider budget, explicit action workflows and eval; core stays offline. |
| PAPER-01 | deferred | No interactive paper pages found. | Reviewed paper content, primary citations and validated presets. |
| LEARN-01 | planned | Existing `/resources` and educational content are present. | Native concept paths/challenges with computed grading and local progress. |
| GALLERY-01 | deferred | No experiment publishing/gallery found. | Wait for private run model and complete security/redaction/moderation review. |
| ARCH-01 | in-progress | Approved target documented in ADR-001; isolated `codex/p1-hono-foundation` adds a local Hono Worker foundation while Next + FastAPI + Redis remain. | Integrate and validate local engines, bindings and deployment domains; FastAPI/Redis retirement remains gated on parity and approval. |
| MIG-01 | in-progress | Native extraction exists in `packages/ml-core` for seeded blobs, logistic-regression construction/probability-grid evaluation, NumPy meshgrid/bounds, and shared sanitization. Existing API adapters still delegate; frozen fixture checks features, labels, class order and probabilities. A versioned 4.5 KB pure-Python wheel is served locally for a limited browser preview. See [`ml-core-extraction-status.md`](../ml-core-extraction-status.md). | Package/image build in network-enabled CI; Pyodide runtime/parity and package-size measurements; remaining algorithms/datasets and route retirement gates. |
| ARCH-02 | in-progress | `LocalMlWorkerClient` provides a narrow request/progress/result/error/cancel protocol; a fixed-command worker pins Pyodide 0.27.7 and validates one supported request. Provenance includes runtime versions and seed. | Browser execution, offline/reload/cancel tests, accessible error handling, shared capability router and broader worker protocol. |
| ARCH-03 | in-progress | Isolated `codex/p1-local-workspace` branch adds a versioned IndexedDB local run history with caps, export, clear and replay (`ee0c525`). | Pending integration/browser quota/eviction tests; restore, sync outbox, conflict/deletion behavior remain. |
| ARCH-04 | in-progress | Isolated `codex/p1-hono-foundation` adds `/v1/health`, truthful `/v1/capabilities`, `/v1/openapi.json`, Zod-derived response contracts, exact-origin CORS, request IDs, safe errors, security headers and read-only body/URL bounds. | Pending review/integration; authentication, scoped persistence, rate/budget enforcement, live origin checks and required cloud integrations are not configured. |
| ARCH-05 | planned | Existing WebSockets implement training/streaming; no versioned worker event contract. | Versioned event lifecycle, sequence/stale handling and worker cancellation. |
| COMPUTE-01 | in-progress | Existing API-backed computation remains the default. Explicit “Run locally · preview” invokes extracted Python through a worker for logistic regression + synthetic blobs only; Pyodide/scikit-learn/scikit-image are lazy-loaded, results are actual fitted probabilities/contours, and output provenance is labeled. | Browser runtime/parity and privacy/network trace; all other algorithms/labs and offline availability remain unimplemented. |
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
| Bundled dataset license inventory | P0, CORE-02, SEC-01 | in-progress | `register_all_datasets()` registry inspection: 25 entries (12 scikit-learn/Public Domain claims; 12 Kaggle/CC0 claims; 1 Kaggle/DbCL-1.0 claim). `backend/app/datasets/metadata.py` lacks URL/version/attribution/license-file/checksum fields. Evidence table: `DATASET_LICENSE_AUDIT.md`. | No license pages were counted as proof. Exact source/uploader/version/terms and transformed-file redistribution rights remain unverified; Kaggle data is a release blocker until substantiated or replaced. |
| Offline-safe frontend font initialization | OPS-01, COST-01 | in-progress | `npm run build` exit 0; 12 static pages generated without Google Fonts access. | Replaced `next/font/google` compile fetch with system font stacks in CSS; verify visual typography once browser access works. |
| Held-out metrics and multiclass ROC correctness | CORE-03, ML-03, QA-01 | in-progress | Focused suite: 35 passed. Full backend suite: 71 passed, 1 skipped, 1 joblib Windows-core warning. Stratified CV, no in-sample fallback, micro-average named in ROC chart, and uneven generator sizes covered. | Run on pinned Python 3.11; broaden dataset/model fixtures and inspect calibration, transforms and clustering. |
| Recommendation evidence semantics | CORE-03, ML-02 | in-progress | Numeric heuristic confidence removed from responses/UI; tests assert compatibility field is `null`; included in full suite. | Recommendations remain heuristics and must not imply measured performance. |
| Backend CI executes pytest | QA-01 | in-progress | Workflow installs `requirements-dev.txt` and runs `python -m pytest -q`; local full suite passes on Python 3.13. | Confirm green in pinned Python 3.11 Actions environment. |
| Frontend validation | QA-01, OPS-01 | in-progress | Latest `npm run lint`, `npm run typecheck`, and `npm run build` each exit 0; build generated 12 static pages and `/app` First Load JS is 437 kB. Lint/build report 3 existing source warnings; `next lint` is deprecated. | Resolve warnings, replace deprecated lint command, capture browser/mobile/accessibility evidence. |
| Scientific dataset/evaluation fixes | CORE-03, ML-03, QA-01 | in-progress | Focused P0 command: 35 passed. Latest full backend command with `packages/ml-core/src` on `PYTHONPATH`: 74 passed, 1 skipped, 1 joblib Windows-core warning on Python 3.13. | Expand fixtures to all dataset/model combinations and verify on Python 3.11 before extraction. |
| Clustering grid semantics | CORE-03, ML-02, VIS-03 | in-progress | KMeans grid now uses estimator `predict()`. Other methods identify the 5-NN extrapolation surrogate and DBSCAN noise-label behavior in the metrics panel. `python -m pytest tests/test_clustering_router.py -q`: 3 passed; `npm run typecheck`, `npm run lint`, and `npm run build`: exit 0. | Add stronger algorithm-specific cluster/noise tests and describe projected-space meaning/accessibility in browser review. |
| Native ML core extraction pilot | MIG-01, ML-01, ARCH-02, QA-01 | in-progress | `python -c "import sys,runpy; sys.path.insert(0,r'packages/ml-core/src'); sys.argv=['pytest','-q']; runpy.run_module('pytest',run_name='__main__')"`: **74 passed, 1 skipped**, 1 joblib warning on the pre-parity implementation; Python 3.13. Local wheel build succeeded. `docker compose config --quiet`: exit 0. `npm run lint`, `npm run typecheck`, `npm run build`: exit 0. | Rerun the full suite after the pipeline parity fix. Clean Python package installation and image build could not be verified because PyPI is blocked. Pyodide 0.27.7 advertises scikit-learn 1.6.1 and scikit-image 0.25.0, matching backend pins; NumPy 2.0.2/SciPy 1.14.1 differ from native NumPy 2.2.1/SciPy 1.15.0. A pinned package listing does not establish numerical compatibility. |
| Pyodide local preview pilot | MIG-01, ARCH-02, COMPUTE-01, SEC-01, COST-01 | in-progress | Commits `421e25f` + `9c2cd50`. Fixed-command `/workers/ml-core.worker.js`; same-origin, versioned pure-Python wheel at `/ml-core/v0.1.1/` with SHA-256 and streamed-size verification; strict request allowlist; 1,000 sample / 120 grid caps; double-standardization helper shared with the backend visualization pipeline; worker hard-cancel/progress and stale-run handling; worker-specific CSP isolates jsDelivr permission. UI discloses first-run runtime downloads. `node --check frontend/public/workers/ml-core.worker.js`: exit 0; `git diff --check`: exit 0; focused parity test: 4 passed; full Python suite: **75 passed, 1 skipped** on Python 3.13; `npm run typecheck` and `npm run build`: exit 0; build generated 12 static pages and `/app` First Load JS 437 kB. | Pyodide CDN/package load, browser numerical parity, private/offline operation and performance are **not verified**. In-app browser attempts at `127.0.0.1:3000/app` and `localhost:3000/app` timed out despite Next reporting Ready. Security review found no input-data exfiltration path, but third-party runtime assets remain a first-run network dependency. NumPy/SciPy runtime drift vs native versions still needs measured browser tolerance evidence. |
| Upload/provider boundary hardening | SEC-01, COST-01 | in-progress | Tests cover oversize CSV rejection and no provider call without explicit consent; provider mocked call requires consent. Frontend typecheck passes. | Add upstream body-size limits, shared provider quota/budget and authenticated ownership before hosted storage. |
| Browser trace/screenshot/mobile review | P0, UX-01, UX-02, VIS-03, QA-01 | blocked | Tried in-app browser and Edge extension at localhost; both timed out; shell loopback request also timed out. | Repeat when preview server is reachable from an interactive browser. |

## Parallel phase slices (local branches; integration pending)

These are committed isolated worktrees for owner review. Their evidence is specific to each slice; none is merged into this status branch, and no production or remote deployment occurred.

| Slice / requirement IDs | Branch / commit | Evidence observed | Status and remaining work |
|---|---|---|---|
| Guest local run workspace — CORE-01, ARCH-03, COMPUTE-01, SEC-01 | `codex/p1-local-workspace` / `ee0c525` | Focused Node suite: 4/4; temporary TypeScript project check: exit 0; diff check: exit 0. Adds versioned IndexedDB immutable snapshots, bounded export/clear, replay with API fetch suppressed, and compatible comparison with probability-grid MAE labeled as surface difference. | In-progress, pending branch review/integration. Browser IndexedDB behavior and integrated production build unverified; currently supports only local blobs/logistic runs. |
| Hono Worker API foundation — ARCH-01, ARCH-04, SEC-01 | `codex/p1-hono-foundation` / `e03afe3`, `ba97871` | In `api/`: `npm test`: 10/10; `npm run typecheck`: exit 0; `npx wrangler deploy --dry-run --env preview`: exit 0 (package-only, no deployment); diff check: exit 0. Routes `/v1/health`, `/v1/capabilities`, `/v1/openapi.json`; exact-origin CORS; request ID, safe error envelope, security headers; read-only requests reject body, URL over 2,048 chars, writes and query strings. | In-progress, pending branch review/integration. Local server/browser and production origins unverified. No D1/R2/auth/sync/AI; legacy FastAPI remains. Fresh npm audit could not refresh due registry DNS, although install reported zero vulnerabilities. |
| Neural lab — DL-01, DL-02, DL-03, ML-03 | `codex/p2-neural-lab` / `26f388f` | `npm run test:neural`: 5/5; `npm run typecheck`: exit 0; `npm run build`: exit 0 and route table includes `/labs/neural`. Bounded seeded TensorFlow.js XOR training and model-derived inspection/visualization. Exact Next/eslint-config-next patch to 15.5.29 removed the critical audit finding. | In-progress, pending branch review/integration. `npm audit --omit=dev` reports 8 findings (2 moderate, 6 high), zero critical. Browser training/cancellation, mobile/GPU and screen-reader behavior unverified; remaining audit findings need separate review. |
| Retrieval lab — RAG-01, RAG-02, RAG-04 | `codex/p3-rag-lab` / `82726c9` | `node --test frontend/tests/retrieval-core.test.mjs`: 6/6; `git diff --check`: exit 0. Implements real chunk offsets, BM25 term scoring, fixed relevance-labeled queries and actual retrieval metrics. | In-progress, pending branch review/integration. Build compiled and generated pages but final tracing failed with Windows `EPERM`; no successful integrated build or browser review. |
| Tokenizer and position lab — LLM-01 | `codex/p3-tokenizer-lab` / `0155bce` | `node --test tests/llm/tokenizer-core.test.mjs`: 7/7; core syntax and diff checks pass. Uses actual byte-level BPE merges, UTF-8 IDs, UTF-16 source spans, count vectors and position transforms. | In-progress, pending branch review/integration. No frontend dependencies in isolated worktree, so typecheck/build/browser review remain unverified. |
| Transformer microscope — LLM-02 | `codex/p3-transformer-microscope` / `4452bd1` | `node --experimental-strip-types --test tests/transformer/tiny-transformer.test.mjs`: 6/6; diff check: exit 0. Fixed-weight causal forward pass surfaces actual intermediate tensors and final logits/probabilities. | In-progress, pending branch review/integration. Typecheck/build/browser checks unverified; pretrained models and generation remain out of scope. |
| Agent trace lab — AGENT-01, AGENT-02 | `codex/p4-agent-trace` / `c991456` | `node --experimental-strip-types --test src/lib/agents/workflow.test.mjs`: 7/7; worker syntax check and diff check: exit 0. | In-progress, pending branch review/integration. Typecheck/build/browser rendering unverified because dependencies were unavailable; fixed local workflow only. |
| Reinforcement learning lab — RL-01 | `codex/p5-rl-lab` / `31f6378` (includes `182f44c`) | `node --experimental-strip-types --test tests/rl/gridworld.test.mjs`: 9/9; diff check: exit 0. Includes seeded MDP, Bellman value iteration, Q-learning/SARSA updates, bounded evaluation/comparison, and trace-action regression coverage. | In-progress, pending branch review/integration. Typecheck/build/browser review unverified; DQN/PPO and broader shell integration remain deferred. |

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

## Update instructions

Update this file with requirement ID, status, implementation evidence, exact test command and exit result, architecture decisions, remaining work, and PR/commit reference for every slice. Do not mark an item verified based on a build or static route alone. Keep overall completion open until `UPDATE.md` §16 and required user journeys have evidence.\n
