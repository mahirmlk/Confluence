# Confluence implementation status

**Last updated:** 2026-11-27
**Current phase:** P0 — Discovery and baseline
**Branch:** `feature/frontend-work` (`e01c0c9`, same commit as local `main`)
**P0 implementation commit:** `1ed1675` (`fix: establish Confluence P0 scientific and privacy baseline`)
**Specification:** [`UPDATE.md`](../../UPDATE.md)
**Status vocabulary:** `planned`, `in-progress`, `verified`, `deferred`, `blocked`. `Verified` means the stated evidence was observed, not that the entire requirement group is complete.

## Current implementation summary

- Existing application: functional Next.js frontend + FastAPI/scikit-learn backend; production browser behavior has not yet been manually verified in this environment.
- Current scope in code: 38 algorithm entries, 25 registered datasets, classical ML visualizer, training/comparison/explanation/tools and related REST/WebSocket APIs.
- P0 work in this branch: removed build-time Google Fonts fetching; corrected silent in-sample metric fallbacks; fixed multiclass ROC, stratification, uneven generator sample counts and class-label explanations; removed unsupported recommendation confidence percentages; bounded upload reads; made remote assistant calls require explicit per-request consent; updated CI to execute pytest; corrected stale security guidance; added regression coverage and audit/ADR records.
- Infrastructure retirement: **not started**. FastAPI, Redis, Docker and routes remain in the repository.
- No claim is made that any of the nine new labs, Hono/D1/R2, Pyodide or local-first persistence is implemented.

## Requirement matrix

| Requirement ID | Status | Current evidence / work | Remaining work / gate |
|---|---|---|---|
| P0 | in-progress | Repository/architecture audit and baseline/ADR/status docs; focused regressions 35 passed; full backend suite 71 passed/1 skipped on Python 3.13; frontend lint/typecheck/build exit 0. | Python 3.11 evidence, browser screenshots/network traces, dataset license audit, remaining numerical/security review. |
| UX-01 | planned | Existing `/app` shell and controls inspected. | Shared lab shell, resizable/collapsible panels, command palette, mobile inspector and preferences; regression journeys. |
| UX-02 | planned | Current UI has no audience mode switcher. | Learn/Explore/Research modes preserving experiment state and visible caveats. |
| VIS-01 | planned | Existing algorithm encyclopedia/explanations exist; no typed lesson contract audited/implemented. | Every shipped module needs context, intuition, interaction, steps, math, measured evidence, professional inspection, challenge, references. |
| VIS-02 | planned | Existing live backend output; no common provenance badge/contract. | Live/simulation/replay/illustration mode and source/timestamp/run evidence. |
| VIS-03 | planned | Existing Canvas/Three.js interactions; browser evidence unavailable. | Accessible linked views, truthful playback, stale-job cancellation, reduced motion and keyboard/touch alternatives. |
| VIS-04 | planned | Existing chart/canvas/metric components inspected. | Shared composable visualization primitives, data contracts and visual regression gallery. |
| CORE-01 | planned | Zustand stores current selections only; no local run history. | Guest local projects, immutable snapshots, branch/compare/replay, lineage and exports. |
| CORE-02 | in-progress | 25 dataset entries, upload, synthetic generation, metadata and sample views exist. | Dataset Studio schema/modality/license/hash/split/leakage, safe local upload and derived-data deletion. |
| CORE-03 | in-progress | Held-out metrics have no training fallback; stratified CV, learning-curve and comparison splits; micro-averaged multiclass ROC; class labels and tree counts mapped correctly in explanations; recommendation heuristics no longer present fake confidence. Regression coverage added. | Verify preprocessing/split validity, calibration, seeds, clustering and all numerical assumptions. |
| MATH-01 | deferred | No foundations lab identified. | Implement progressive foundations modules and checked linked numerical examples. |
| ML-01 | planned | Current classical algorithm registry and visualization pipeline exist. | Reuse Python core; feature pipelines, leakage-safe fit/transform and faithful notebook export. |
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
| COPILOT-01 | planned | Existing assistant supports local templates and configured remote provider; no consent/budget contract. | Deterministic grounding first, explicit provider consent, budget, actions and eval; core stays offline. |
| PAPER-01 | deferred | No interactive paper pages found. | Reviewed paper content, primary citations and validated presets. |
| LEARN-01 | planned | Existing `/resources` and educational content are present. | Native concept paths/challenges with computed grading and local progress. |
| GALLERY-01 | deferred | No experiment publishing/gallery found. | Wait for private run model and complete security/redaction/moderation review. |
| ARCH-01 | in-progress | Approved target architecture documented in ADR-001; current deployment remains Next + FastAPI + Redis. | Local engines and Hono/Workers foundation, runtime/cost/browser validation. |
| MIG-01 | planned | Existing source locations and dependencies identified; no Python extraction yet. | Freeze fixtures, pure-core extraction, native/Pyodide parity and only then remove server glue. |
| ARCH-02 | planned | No engine router or shared module registry/protocol found. | Capability router, worker events and truthful provenance. |
| ARCH-03 | planned | No Dexie/OPFS/local-first run store or sync outbox found. | Local storage, export/restore, conflict/deletion behavior and explicit sync. |
| ARCH-04 | planned | FastAPI is current production API; no Hono app found. | Bounded Hono API, auth/schema/origin/budget controls and integration tests. |
| ARCH-05 | planned | Existing WebSockets implement training/streaming; no versioned worker event contract. | Versioned event lifecycle, sequence/stale handling and worker cancellation. |
| COMPUTE-01 | planned | Compute remains API-backed; target nine-lab runtime matrix absent. | Deliver at least an honest usable local/live/replay path for each module as features ship. |
| SEC-01 | in-progress | Upload read bound and provider consent implemented with tests; corrected `SECURITY.md`; Docker/CI supply-chain findings recorded. | Tenant-bound artifacts, request body limits, shared quotas/budgets, secret/dependency scanning, CSP, threat-model test coverage. |
| OPS-01 | planned | Docker and health check exist; no new serverless runbooks/metrics. | Browser/device performance, recovery, deployment and rollback evidence. |
| COST-01 | planned | Optional Redis and current hosted API exist; no lab compute budgets. | Local routing, caches, batching, caps, measured cost/accounting, provider budget and kill switch. |
| QA-01 | in-progress | 59 passed/1 skipped on baseline system Python 3.13; focused metric tests passed. CI now includes pytest. | Verify full updated suite under Python 3.11, Pyodide parity, UI/E2E/accessibility/performance/security tests. |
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
| Frontend validation | QA-01, OPS-01 | in-progress | `npm run lint`, `npm run typecheck`, and `npm run build` each exit 0; build generated 12 static pages and `/app` First Load JS is 435 kB. Lint/build report 3 existing source warnings; `next lint` is deprecated. | Resolve warnings, replace deprecated lint command, capture browser/mobile/accessibility evidence. |
| Scientific dataset/evaluation fixes | CORE-03, ML-03, QA-01 | in-progress | Latest focused command `python -m pytest tests/test_metrics.py tests/test_classification_endpoints.py tests/test_datasets_upload.py tests/test_hardening.py -q`: 35 passed. Full `python -m pytest -q`: 71 passed, 1 skipped, 1 joblib Windows-core warning on Python 3.13. | Expand fixtures to all dataset/model combinations and verify on Python 3.11 before extraction. |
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
| J13 | planned | P1/P2. Current compute depends on the API; no offline local run flow exists. |
| J14 | planned | P1/P3. Device fallback and bounded local model behavior are not implemented. |
| J15 | deferred | P4. No hosted AI budget reservation or provider kill switch exists. |
| J16 | deferred | P1 cloud slice. No account, D1/R2 sync or cross-device conflict handling exists. |
| J17 | planned | P1. Native API baseline exists, but extraction, Pyodide parity and stale-run cancellation are not implemented. |

## Update instructions

Update this file with requirement ID, status, implementation evidence, exact test command and exit result, architecture decisions, remaining work, and PR/commit reference for every slice. Do not mark an item verified based on a build or static route alone. Keep overall completion open until `UPDATE.md` §16 and required user journeys have evidence.\n
