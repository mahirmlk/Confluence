# Remaining-work audit — UPDATE.md vs codebase

**Date:** 2026-12-10 · **Baseline:** `codex/p1-local-csv-run-input` @ `a46899d` (PR #38 head, 363 commits ahead of `main`)
**Integration branch (history):** `feature/frontend-work` — PRs #1–#39 merged there in small, reviewed, single-concern slices (`codex/p*` branches). PR #38 is the open mega-branch carrying P1; new work stacks on it and retargets after it merges.
**Companion:** [`IMPLEMENTATION_STATUS.md`](IMPLEMENTATION_STATUS.md) remains the live ledger (50 in-progress / 2 planned / 2 deferred / 0 verified at last update). This file is the gap cross-check: every UPDATE.md requirement ID → code evidence → remaining slice. Keep the two in sync at each phase gate.

Method: UPDATE.md read in full (1047 lines); route/package/API inventories taken from the working tree; ancestry checked with `git merge-base --is-ancestor`; PR history from `gh pr list`. "Evidence" below names real files/routes verified present on the baseline unless marked absent.

## Sessions slices landed on top of the baseline

| PR | Branch | Requirement IDs | What it added |
|---|---|---|---|
| #40 | `codex/ux01-mobile-inspector` | UX-01, VIS-03 | Mobile analysis-inspector bottom sheet with focus management, Escape-to-close, `aria-expanded/controls` on all triggers; fixed `winW` use-before-declaration (typecheck was red on the WIP). Tests 6/6, typecheck 0. |
| #41 | `codex/p5-matrix-foundations` | MATH-01, VIS-01–04, ARCH-02, CORE-01 | `/labs/foundations/matrices`: bounded 2×2 kernel (transform, det/trace/rank, verified inverse, distinct/repeated/complex eigensystem) in a local worker; registry #17→18; guest save/replay + comparison. Tests: matrix 7/7, engine 12/12, api 70/70. |
| #42 | `codex/p5-flow-matching` | GEN-01, VIS-01–04, ARCH-02 | Flow-matching section on `/labs/generative`: exact analytic velocity field for Gaussian-mixture targets, Euler vs midpoint, reduced-motion playback, JSON evidence. Tests: flow 7/7, diffusion regressions green. |
| #44 | `codex/p1-grounded-copilot-refresh` | COPILOT-01 | Integrated the dangling grounded-copilot commit onto the merged P1 tip; deterministic provider-off explainer at `/labs/copilot`, palette-wired. Copilot 6/6, workspace 61/61. |
| #45 | `codex/p5-paper-attention` | PAPER-01 | First interactive paper page `/research/attention` with live masked-attention demo from the tiny-transformer fixture. Tests 4/4. |
| #46 | `codex/p5-svd-foundations` | MATH-01 | `/labs/foundations/svd`: 2×2 SVD kernel (singular values/vectors, verified reconstruction, Eckart–Young rank-1 error, condition number), worker + registry + artifact wiring (catalog 19 → 20). Tests: svd 7/7, engine 12/12, api 70/70. |
| #47 | `codex/p2-info-theory` | MATH-01 | `/labs/foundations/information-theory`: entropy/cross-entropy/KL/JS for two editable 4-outcome distributions with honest infinite-support handling (catalog 20 → 21). Tests: info 7/7, engine 12/12, api 70/70. |
| #48 | `codex/p2-bayes-foundation` | MATH-01 | `/labs/foundations/bayes`: prevalence/sensitivity/specificity → PPV/NPV, LR±, posterior odds, expected frequency table (catalog 21 → 22). Tests: bayes 6/6, engine 12/12, api 70/70. |
| #49 | `codex/p2-chain-rule-autodiff` | MATH-01 | `/labs/foundations/chain-rule`: one-neuron forward/backward with local derivatives, central finite-difference check, gradient-step preview, dead-ReLU challenge (catalog 22 → 23). Tests: chain 6/6, engine 12/12, api 70/70. |
| #50 | `codex/p2-discrete-probability` | MATH-01 | `/labs/foundations/discrete-probability`: exact binomial PMF/CDF/tails, mean/variance/modes via term-ratio recurrence, no sampling (catalog 23 → 24). Tests: binomial 6/6, engine 12/12, api 70/70. |
| #51 | `codex/p2-derivatives-calculus` | MATH-01 | `/labs/foundations/derivatives`: cubic f/f′/f″ analytic vs finite-difference, tangent/secant geometry, critical points classified by f″ (catalog 24 → 25). Tests: derivatives 6/6, engine 12/12, api 70/70. |
| #52 | `codex/p2-span-bases` | MATH-01 | `/labs/foundations/span-bases`: αa+βb combinations, determinant-as-area, Cramer coordinates with reconstruction check, dependent-collapse reporting (catalog 25 → 26). Tests: span 6/6, engine 12/12, api 70/70. |
| #53 | `codex/p2-sampling-statistics` | MATH-01 | `/labs/foundations/sampling-statistics`: 200 seeded experiments vs exact σ/√n theory, empirical coverage of z-intervals, SE curve (catalog 26 → 27). Tests: sampling 6/6, engine 12/12, api 70/70. |
| #54 | `codex/p2-optimization-contours` | MATH-01 | `/labs/foundations/optimization`: GD vs momentum vs Adam on ill-conditioned quadratic contours, stability-limit divergence, condition number (catalog 27 → 28). Tests: optimization 7/7, engine 12/12, api 70/70. |
| #55 | `codex/p2-multivariable-calculus` | MATH-01 | `/labs/foundations/multivariable-calculus`: partials/gradient/Hessian classification/stationary solve/directional derivative with FD checks on a two-variable quadratic (catalog 28 → 29). Tests: multivariable 6/6, engine 12/12, api 70/70. |
| #56 | `codex/p2-mutual-information` | MATH-01 | `/labs/foundations/mutual-information`: exact discrete MI with decomposition-identity residual check, conditional entropies, normalized MI (catalog 29 → 30). Tests: MI 6/6, engine 12/12, api 70/70. |
| #57 | `codex/p1-ml02-counterfactuals` | ML-02 | Python ml-core v0.1.66 counterfactual kernel + Pyodide worker op + /app panel: first misclassified holdout sample, minimal single-feature flip over training quantiles, immutable feature, honest no-flip states. Tests: native 5/5, worker-route 1/1, runtime-cache/result-cache pins updated. |
| #58 | `codex/p1-ml02-pdp-ice` | ML-02 | Python ml-core v0.1.67 PDP/ICE kernel + worker op + /app panel: training-quantile grid, holdout ICE curves, PDP mean + spread, proba/decision-function semantics. Tests: native 4/4, worker-route 1/1, pins updated. |
| #59 | `codex/p1-ml03-imbalance` | ML-03 | Python ml-core v0.1.68 imbalance kernel + worker op + /app panel: train-only prevalence/resampling/class-weight, threshold sweep, PR/ROC, cost matrix, baseline. Tests: native 6/6, worker-route 1/1, pins updated. |
| #60 | `codex/p1-ml03-hyperparameter-search` | ML-03 | Python ml-core v0.1.69 single-parameter search kernel + worker op + /app panel: shared 60/20/20 splits, validation-only selection, untouched-test refit report, trace chart. Tests: native 3/3, worker-route 1/1, pins updated. |
| #61 | `codex/p3-rag-ingestion` | RAG-01 | `/labs/retrieval/ingestion`: local .txt/.md upload (bounded, binary-rejected, page-memory only) → same chunker/BM25 over user corpus → immutable delete with index rebuild. Tests: ingestion 5/5, retrieval core 11/11 regression. |
| #62 | `codex/p3-embedding-explorer` | RAG-01/02 | Signed token-hashing embeddings (labeled teaching surrogate, not neural) + cosine dense search + BM25/dense RRF hybrid with per-source ranks, wired into the ingestion page modes. Tests: embedding 5/5, retrieval regressions green. |
| #63 | `codex/p2-nn-builder-minimal` | DL-01 | Minimal MLP builder in the neural lab: validated 1–4 hidden dense/dropout spec with shape/parameter accounting, dedicated TF.js worker training on seeded XOR, disposal-verified. Tests: builder 7/7, neural regressions green. |
| #64 | `codex/p2-optimizer-race` | DL-01/DL-03 | Matched-condition SGD/momentum/RMSProp/Adam/custom-AdamW race on the builder path: identical data/split/init/budgets, validation trajectories, divergence early-stop, winner by validation loss, tensor-disposal verified for every optimizer (incl. TF momentum accumulator cleanup). Tests: race 5/5, builder/neural regressions green. |
| #65 | `codex/p2-sequence-models` | DL-04 | Tiny sequence lesson in the neural lab: simpleRNN vs LSTM on seeded first-token recall (length 3–16), manual RNN unroll verified against TF model, per-timestep BPTT input gradients, disposal-verified (incl. variable-backing-tensor cleanup). Tests: sequence 5/5, neural regressions green. |
| #66 | `codex/ux-workspace-route` | UX-01, CORE-01 | `/workspace` browser over the existing guest IndexedDB store: project filter, lineage run tree, baseline set, run comparison (changed params + grid metrics), experiment manifest + draft exports, confirmed clear. Tests: route contract 1/1, workspace store 61/61 regression. |
| #67 | `codex/ux-evals-route` | EVAL-01, UX-01 | `/evals` Evaluation Studio: saved Autopsy artifacts adapted to versioned suites (coverage + macro metrics), failing-case drilldown, baseline/candidate comparison, regression gate with tolerance/coverage controls; other lab artifacts listed without fabricated metrics. Tests: route contract 1/1, suite/autopsy regressions green. |
| #68 | `codex/ux-experiment-detail` | UX-01, CORE-01 | `/experiments/[id]` detail route over the guest store: notes/tags editing, baseline management, member runs with export, parent/child experiment links, manifest export, honest not-found state; workspace experiment titles deep-link here. Tests: route contract 1/1, workspace store 61/61, production build green. |
| #69 | `codex/ux-docs-route` | UX-01 | `/docs` index page: start-here links to shipped surfaces, labs index generated from the lab registry (30 entries, cannot drift), core concepts (local-first compute, guest workspace, artifacts, honest evidence), legacy FastAPI bridge endpoint table verified against `docs/API.md` and labeled not-retired, repository doc paths. Tests: docs-route 1/1 (incl. endpoint-vs-API.md cross-check), palette 8/8, production build green. |
| #70 | `codex/p5-paper-resnet` | PAPER-01 | Interactive ResNet paper page: degradation problem, residual reformulation, basic/bottleneck blocks, computed scalar-Jacobian demo (a^L vs (1+a)^L, log chart, prediction + challenge), non-replication limits, honest vision-lab linkage. Tests: resnet-paper 4/4, attention/docs/palette regressions green, production build green. |
| #71 | `codex/p5-paper-lora` | PAPER-01, LLM-05 | Interactive LoRA paper page: frozen W + trainable B·A update from an exact shared module (planted rank-2 factorization vs best rank-1 power-iteration error, 2dr-vs-d² parameter accounting, α/r merge), prediction + graded challenge, explicit limits (no pretrained model adapted). Tests: lora-paper 4/4, resnet/attention/docs regressions green, production build green. |
| #72 | `codex/p5-papers-rest` | PAPER-01 | Remaining five paper pages in one retained workstream branch: FlashAttention (IO/memory accounting + online softmax merge), DDPM (forward process + posterior), DPO (preference objective arithmetic), MoE/Switch (routing + balance loss + capacity), Flow Matching (conditional OT paths + integration exactness), each with prediction, challenge, limits, lab linkage, palette + docs entries. Tests: papers-rest 6/6, all prior paper suites green, production build lists all 8 `/research/*` routes static. |
| #73 | `codex/p2-dl-depth` | DL-01, DL-03, DL-04 | DL depth workstream: LR schedules (constant/step/exponential/cosine) + gradient clipping (by-value/global-norm) in builder engine, worker validation, and section controls + race passthrough, per-epoch learning_rate/clip-fraction recording, tensor-count-verified under all 5 optimizers; GRU cell in sequence lesson (length-12 recall 100%, finite BPTT gradients, null gate states). Tests: neural-dl-depth 8/8, builder/race/sequence/neural regressions green, production build green. |
| #74 | `codex/p2-dl-normalization-init` | DL-01, DL-03 | Normalization (batch/layer, pre-activation order) + initializer (glorot/heNormal/orthogonal/zeros) lessons in builder + race with runtime provenance; zeros-init symmetry trap measured at chance vs 1.000 for random inits. Tests: neural-dl-norm-init 5/5, builder/dl-depth/race regressions green, production build green. |
| #75 | `codex/p1-ml04-applied` | ML-04 | Applied-ML workstream: anomaly diagnostics kernel (IF/LOF/OCSVM, novelty semantics, planted-anomaly holdout metrics) + active-learning kernel (uncertainty vs random curves) in ml-core v0.1.70 (wheel SHA de0c1b80…, double-build identical, all pins updated), worker handlers + validator ops, Anomaly/ActiveLearning panels in /app; expanding-window walk-forward forecasting with leakage-free empirical intervals + measured coverage in ForecastLab. Tests: backend anomaly+active-learning 6/6, forecast 19/19, runtime/result-cache pin suites green, local-worker harness 105 pass with 4 pre-existing failures (verified identical on clean tip 81cce97). |
| #76 | `codex/p1-ml02-shapley` | ML-02 | Exact interventional Shapley kernel in ml-core v0.1.71 (wheel SHA 3fc1bb5d…, double-build identical, all pins incl. both service-worker hashes updated): all-coalition enumeration vs capped background, efficiency identity asserted, probability/decision-function semantics labeled, SHAP panel in /app. Tests: backend shapley 4/4, pin suites green, production build green. |
| #77 | `codex/p1-fitted-calibration` | ML-02 | Fitted Platt/isotonic calibration kernel in ml-core v0.1.72 (wheel SHA 5300bd46…, double-build identical, all pins updated): 60/20/20 train/calibrate/test with prefit calibrator, raw-vs-fitted ECE/Brier/log-loss + reliability bins on untouched test, FittedCalibrationPanel in /app. Tests: backend fitted-calibration 4/4, pin suites green, production build green. |
| #78 | `codex/p3-llm-embedding-explorer` | LLM-01 | Embedding explorer in the transformer lab over authored interpretable-feature teaching vectors (explicitly not pretrained): exact cosine/dot/euclidean NN search with norms, PCA-2D projection with measured distance distortion + explained variance, dot-vs-cosine divergence from measured norms. Tests: embedding-explorer 6/6, production build green. |
| #79 | `codex/p3-sft-dpo-math` | LLM-05 | Bounded SFT/DPO runs on the tiny fixture (W1-only finite-difference training with momentum): SFT 2.003→1.825 train with held-out dip reported, DPO winp 0.500→0.547 from ln2 start; section in transformer lab with loss curves + honest subset copy. Tests: sft-dpo-training 6/6 incl. analytic-gradient check, production build green. |
| #80 | `codex/p3-rag-rerank-generate` | RAG-02, RAG-04 | Deterministic lexical reranker (coverage/phrase/proximity + normalized BM25, labeled not-neural) + extractive cited answer composer (verbatim sentences, exact offsets, insufficient-evidence refusal) in the retrieval lab with before/after labeled metrics. Tests: retrieval-rerank-answer 6/6 incl. verbatim-citation verification against source documents, production build green. |
| — | `codex/p3-learn-paths` | LEARN-01 | Six guided learning paths (31 steps over shipped lessons/labs/papers, hrefs registry-verified in tests) on /learn with local validated step progress, per-path bars and next-step markers; paths never gate content. Tests: learning-paths 4/4, sigmoid/audience regressions green, production build green. |

## Requirement-by-requirement gaps

Status key: `partial` = real slice exists, named gaps remain · `absent` = no code found · `blocked` = needs owner/remote evidence.

### P0 — Discovery gate · `partial`
Evidence: `docs/update/BASELINE.md`, `ADR-001`, security/license audits; sensitivity validation (`0a7706e`, PR #3); ASGI body cap; LRU rate-limit bounds.
Gaps: browser screenshots/traces (loopback unavailable in authoring env); exact upstream dataset rights for all 25 registry IDs (`DATASET_LICENSE_EVIDENCE_P0.md` — nothing cleared for redistribution); production ingress confirmation. No status claim beyond these artifacts.

### UX-01 Workspace shell · `partial`
Evidence: collapsible sidebar, command palette, resizable panels, `/labs` catalog (17 routes at baseline → 18/19 with #41/#42), audience-mode plumbing, PR #40 mobile inspector sheet.
Gaps: rendered keyboard/screen-reader/mobile review still open (`/workspace` shipped: project filter, lineage run tree, baseline set, compare with changed-parameter table, run/manifest/draft JSON export, clear-workspace with confirm; `/experiments/[id]` shipped: notes/tags editing, baseline management, member runs, parent/child links, manifest export, honest not-found state; `/evals` shipped: Autopsy suite adaptation, failing-case drilldown, regression gate; `/docs` shipped: start-here index, registry-generated labs index, core concepts, legacy FastAPI bridge reference labeled as not-retired, repository doc paths); resizable/fullscreen preferences only partially shared across labs; search covers labs/algorithms but not datasets/lessons/papers uniformly.
Next: browser a11y pass (rendered keyboard/screen-reader/mobile evidence), then ResNet PAPER-01 page.

### UX-02 Audience modes · `partial`
Evidence: Learn/Explore/Research mode state in `/app` + lab switchers; mode preference tests.
Gaps: Learn mode is a prompt, not guided lessons, in most labs; Research raw-value views uneven; mode-switch preservation unverified in browser.

### VIS-01 Learning contract · `partial`
Evidence: full contract in vectors lesson, matrices (#41), flow section (#42), logistic lesson, forecasting/retrieval/transformer sections (authored context+limitations, not all manifest-typed).
Gaps: most modules lack one or more of prediction prompt / step-by-step / expandable derivation / guided challenge / references with content version; KaTeX usage inconsistent. Audit each catalog route against §4.1 checklist; add missing sections per lab (`codex/vis01-*` series, one lab per PR).

### VIS-02 Truthful provenance · `partial`
Evidence: `/app` three-mode labels (PR #8); worker provenance (engine/algorithm/elapsed) on Pyodide + JS workers; `ProvenanceBadge`-style copy in lessons.
Gaps: cross-lab provenance contract not unified; API results lack server run-id/revision stamps; replay-vs-live labeling uneven in older labs (agents, RL).

### VIS-03 Interaction/motion · `partial`
Evidence: reduced-motion buffering in `/app` streaming; PR #40 focus-managed sheet; flow playback honors reduced motion (#42).
Gaps: linked selection (confusion cell ↔ sample ↔ attribution ↔ inspector) exists only in Autopsy path; stale-job cancellation coverage varies by lab; accessible data tables missing on several charts.

### VIS-04 Visualization primitives · `partial`
Evidence: validated line-series contract + learning-curve chart; `ComputeEstimateNote`; shared worker-event parser.
Gaps: no visual-regression gallery; heatmap/tensor/network/tree/timeline primitives mostly lab-local; chart-library decision (D3/Plotly/ECharts/React Flow) not yet recorded as ADR.

### CORE-01 Workspace/Time Machine · `partial`
Evidence: IndexedDB guest store v2–v7 (runs, annotations, baselines, projects, lineage, drafts, outbox), immutable snapshots, replay/compare/export incl. notebook; Hono sync with revision/idempotency (api tests 70/70).
Gaps: browser upgrade/quota/eviction evidence; distinct Experiment entity UI (API exists, `/workspace` route absent); cross-device conflict UX; OPFS not used (IndexedDB only); storage-eviction recovery messaging present but unverified in browser.

### CORE-02 Dataset Studio · `partial`
Evidence: `/datasets` registry + local CSV/TSV/TXT/JSON profiling (PR #39), SHA-256 fingerprints, stable row IDs, handoff to pipeline (PR #37/#38).
Gaps: license/redistribution rights unresolved (see P0); no time-series/image/text/RL modalities beyond tabular; schema/domain validation and indirect proxy-leakage checks basic; PDF ingestion absent (correctly gated).

### CORE-03 Scientific integrity · `partial`
Evidence: train-only fitting in pipeline/Autopsy/diagnostics; chronological forecasting split; held-out sensitivity (no training fallback); corrected recommendation semantics.
Gaps: multiclass calibration, regression intervals, grouped/time splits beyond forecasting, PCA-projection labeling consistency across all result types.

### MATH-01 Foundations · `partial` (all 11 §6.1 rows have a shipped module; sub-scopes remain)
Evidence: `/labs/foundations/vectors` (dot/cosine/projection); `/labs/foundations/matrices` (#41: transform, det, rank, inverse check, eigensystem incl. complex); `/labs/foundations/svd` (#46: singular values/vectors, ellipse image, verified full reconstruction, Eckart–Young rank-1 error = σ₂, condition number, energy fractions; zero/singular cases report undefined honestly); `/labs/foundations/information-theory` (#47: entropy nats/bits, cross-entropy decomposition H+KL, asymmetric KL both directions, JS divergence; support mismatch reports infinite honestly); `/labs/foundations/bayes` (#48: prevalence/sensitivity/specificity → PPV/NPV, likelihood ratios, posterior odds, expected frequency table per 10,000; classic 1%-prevalence PPV = 1/6 case); `/labs/foundations/chain-rule` (#49: forward/backward scalar autodiff with finite-difference verification and dead-ReLU revival challenge); `/labs/foundations/discrete-probability` (#50: exact binomial PMF/CDF/tails via recurrence, mean/variance/modes, expected counts labeled non-sampled); `/labs/foundations/derivatives` (#51: cubic analytic derivatives vs finite differences, tangent/secant, critical points by f″ sign, inflection); `/labs/foundations/span-bases` (#52: combination parallelogram, determinant-as-area, Cramer coordinates, dependent collapse); `/labs/foundations/sampling-statistics` (#53: 200 seeded experiments vs σ/√n theory, empirical coverage); `/labs/foundations/optimization` (#54: GD/momentum/Adam race on ill-conditioned contours with stability-limit divergence reporting); `/labs/foundations/multivariable-calculus` (#55: partials/gradient/Hessian/stationary/directional on a two-variable quadratic with FD checks); `/labs/foundations/mutual-information` (exact discrete MI, conditional entropies, decomposition residual).
Gaps (UPDATE.md §6.1 rows): editable non-2×2 multiplication/image decomposition, branching autodiff graphs (single-chain shipped), other distributions (normal/Poisson/exponential) — binomial + seeded sampling/CI shipped, statistics hypothesis-testing extensions, Jacobian for vector outputs (scalar gradient shipped). Mutual information shipped. Progression links exist (vectors→retrieval; matrices→classical ML; SVD→PCA/LoRA; entropy→logistic-regression loss; Bayes→classical ML; chain rule→neural lab; binomial→statistics; derivatives→chain-rule; span→retrieval; sampling→forecasting; multivariable→optimization; MI→decision-tree lesson links).
Next PRs: ML-02 counterfactuals / PDP-ICE (Python-core slices), then RAG ingestion, NN builder, /workspace route.

### ML-01 Pipelines · `partial`
Evidence: PR #37 pipeline lab (ColumnTransformer, train-only transforms, selection/PCA, transformed samples, leakage lesson, code export); CSV mapping in `/app`.
Gaps: visual DAG editor with node schema/fit-state (current UI is form-based); graph-to-code mapping partial; categorical scope limits.

### ML-02 Diagnostics/Explainability · `partial`
Evidence merged: permutation importance (PR #33), calibration (PR #34), subgroup diagnostics (PR #35), shift diagnostics (PR #36), Autopsy (PRs #6/#7), single-feature counterfactuals on seeded binary fixtures (#57, ml-core v0.1.66), partial dependence + ICE on seeded binary fixtures (ml-core v0.1.67: training-quantile grid, holdout ICE curves with PDP mean + spread, proba-or-decision-function semantics labeled), exact interventional Shapley attributions (ml-core v0.1.71: all 2^n coalitions enumerated against a capped seeded background, efficiency identity exact by construction and asserted in tests, output semantics + limitations stated, SHAP panel in /app — genuine Shapley computation, not a relabeled heuristic); fitted Platt/isotonic calibration (ml-core v0.1.72: 60/20/20 train/calibrate/test protocol via prefit calibrator, raw-vs-fitted ECE/Brier/log-loss + reliability bins on the untouched test, FittedCalibrationPanel in /app beside the raw diagnostics).
Gaps: PDP/ICE + counterfactuals + SHAP + fitted calibration for mapped CSV/multiclass (synthetic binary only), fairness beyond exploratory slices, drift methods beyond PSI-on-bins. Browser parity for all diagnostics unverified.
Next: LLM embedding explorer workstream.

### ML-03 Training/evaluation extensions · `partial`
Evidence: leakage toggle (PR #37); CV/learning curves on held-out data; class-imbalance diagnostics (#59, ml-core v0.1.68); bounded single-parameter hyperparameter search (ml-core v0.1.69: shared 60/20/20 splits, validation-only selection, winner refit scored once on untouched test, trace chart).
Gaps: multi-parameter/parallel-coordinates search (Optuna export-only reference), bias/variance decomposition, advanced-metrics formula/units matrix, imbalance/search for mapped CSV/multiclass (synthetic only in v1).

### ML-04 Applied ML · `partial`
Evidence: `/labs/forecasting` (naive/seasonal/OLS baselines, chronological holdout, train-only MAD detector, PRs via #1 integration); anomaly slice in same lab; ML-04 workstream (this branch): held-out anomaly diagnostics (ml-core v0.1.70 — Isolation Forest / LOF-novelty / One-Class SVM fit on clean train only, planted-anomaly holdout with known labels, train-quantile threshold, precision/recall/F1/ROC-AUC/AP measured; AnomalyPanel in /app), pool-based active learning (identical seeded start, uncertainty-margin vs random batches, fixed never-queried holdout accuracy curves; ActiveLearningPanel), expanding-window walk-forward forecasting with leakage-free empirical-residual prediction intervals and measured coverage (ForecastLab section over the displayed series; 90% nominal intervals covered 0.87–0.91 on the seeded probe).
Gaps: imported series; detectors/active learning on mapped CSV/multiclass (seeded fixtures only); semi-supervised label propagation beyond uncertainty sampling.

### DL-01…DL-04 Deep learning · `partial` (tiny fixed network + minimal builder)
Evidence: `/labs/neural` bounded TF.js XOR worker training, activation substitution (tanh/ReLU/Leaky/sigmoid on measured preactivations), representation debugger, PyTorch export; minimal architecture builder section (1–4 hidden dense layers with units/activation/dropout, live shape propagation + parameter/memory accounting, dedicated TF worker training on the same seeded XOR fixture, disposal-verified); matched-condition optimizer race (SGD/momentum/RMSProp/Adam/custom AdamW with decoupled decay — TF.js core has no AdamW; per-optimizer validation trajectories, divergence detection, tensor-count-verified disposal incl. TF momentum accumulator cleanup); sequence lesson (simpleRNN vs LSTM vs GRU on seeded first-token recall, manual simple-RNN unroll verified against TF model, per-timestep BPTT input-gradient magnitudes, disposal-verified); DL depth workstream (per-epoch LR schedules constant/step/exponential/cosine in builder + race with recorded learning_rate per epoch — incl. SGD/momentum cached-tensor LR retuning verified at step boundaries; gradient clipping by-value and global-norm via an applyGradients wrapper with per-epoch clipped-step fractions, tensor-count-verified under all five optimizers; GRU cell reaching 100% validation on length-12 recall with finite BPTT gradients and honest null gate states); normalization + initialization lessons (batch/layer norm in pre-activation order + glorot/heNormal/orthogonal/zeros initializers in builder + race, runtime provenance recorded; zeros-init symmetry trap measured stuck at chance 0.500 while random inits reach 1.000, tensor-count-verified).
Gaps: builder layer types beyond dense/dropout (conv/pool/embedding in their labs), reorder UX, live per-layer gradient norms in builder context (only selected-sample norms returned), attention sequence training (simpleRNN/LSTM/GRU shipped; normalization + init lessons shipped below). Hand-verified 2-H-1 checks exist; browser worker/device evidence open.
Next: ML-04 workstream (detectors, walk-forward forecasting, active learning).

### LLM-01…LLM-05 · `partial` (teaching fixtures, no pretrained model)
Evidence: `/labs/tokenizer` byte-BPE + positions; `/labs/transformer` fixed-weight 1-block causal pass; `/labs/text-generation` seeded sampling on tiny-transformer logits; `/labs/inference-efficiency` analytic KV/precision calculator; LoRA ΔW=(α/r)AB controls on the toy MLP; embedding explorer section in the transformer lab (authored interpretable-feature teaching vectors — explicitly NOT pretrained — with exact cosine/dot/euclidean nearest neighbors, norms, PCA-2D projection with measured distance distortion 0.754 and explained-variance readout; dot-vs-cosine ranking divergence demonstrated from measured norms); bounded SFT/DPO fixture runs (only the 16 W1 entries trainable, central finite-difference gradients with momentum: SFT train loss 2.003→1.825 with held-out logp honestly dipping −1.306→−1.339, DPO win probability 0.500→0.547 from the ln2 start — subset-restriction limits measured, not hidden).
Gaps: real sentence-vector embeddings behind the same interface (pinned Transformers.js/ONNX revision/license); pretrained small model with honest unavailable-internals labeling; live KV-cache on/off measurements; mechanistic interpretability (logit lens, patching, ablation); GRPO/verifiable-reward lessons beyond the shipped bounded SFT/DPO fixture runs; WebGPU probe/fallback reporting.
Next: pretrained embedding path behind the explorer interface, then RAG reranking/generation workstream.

### RAG-01…RAG-04 · `partial` (fixed authored corpus + local user ingestion, BM25 only)
Evidence: `/labs/retrieval` deterministic chunking with source offsets, BM25 + term contributions, multi-query fusion, byte-budget packing, curated graph, Recall@k/P@k/MRR/nDCG on labeled queries; `/labs/retrieval/ingestion` local .txt/.md upload (bounded, binary-rejected, page-memory only), same chunker/BM25 over user corpus, immutable delete with index rebuild (deleted text verifiably unsearchable), palette + lab discoverability links; deterministic lexical reranker + extractive cited answers in the retrieval lab (coverage/phrase/proximity features blended with normalized BM25, rank before/after table, labeled-fixture metrics before/after; answers copy sentences verbatim with exact document-offset citations and refuse below a coverage threshold — verified verbatim in tests).
Gaps: PDF parsing (deliberately excluded), persistence across reload, real neural embeddings (hashing surrogate shipped), neural cross-encoder reranker (lexical shipped, labeled), HNSW/IVF (local bounded or labeled simulation), generative answers + faithfulness eval (extractive shipped), prompt-injection sandbox cases.
Next: real embedding model behind the same interfaces (pinned Transformers.js/ONNX, license-checked).

### AGENT-01…AGENT-04 · `partial` (fixed workflow + guardrails lesson)
Evidence: `/labs/agents` bounded lookup workflow with trace/replay/cancel; `/labs/agents/guardrails` in-memory MCP-shaped policy lesson (explicitly non-wire-compatible); `/labs/agent-evaluation` fixed 4-case suite + regression gate.
Gaps: editable typed graph builder + templates (router, plan-execute, evaluator-retry), span waterfall/redaction persistence, wire-compatible MCP sandbox server (pinned protocol version), fault injection breadth (timeouts, malformed tool output, missing tools, rate limits), CI exit/report export for gates.

### CV-01 Vision · `partial` (9×9 synthetic fixture)
Evidence: `/labs/vision` correlation/pooling/masks/segmentation metrics/connected components on fixed fixture.
Gaps: editable kernel over user-scale pixels, learned CNN inspector, Grad-CAM/occlusion, detection boxes/IoU/NMS, segmentation models, ViT patches, multimodal dual-encoder retrieval, uploads with EXIF-safety.

### RL-01 · `partial` (tabular gridworld)
Evidence: `/labs/reinforcement` seeded MDP, value iteration, Q-learning/SARSA, 4-seed equal-budget comparison, Q-table + replay.
Gaps: MDP builder editing beyond presets, reward-shaping misspecification lesson, DQN (replay buffer/target network), policy gradients/actor-critic/PPO, post-training bridge toy.

### GEN-01 · `partial`
Evidence: 1D analytic diffusion (exact posteriors, honest non-trained labeling); flow-matching section (#42: analytic 2D transport, Euler/midpoint).
Gaps: autoencoder/VAE (reparameterization, ELBO), GAN alternating training + mode-collapse signals, diffusion on images (2D toy distributions beyond 1D mixture), conditioning/guidance, sampler/NFE comparison, authentic pretrained replay with provenance. Flow ≠ diffusion ≠ normalizing-flow distinctions documented in #42; VAE/GAN remain the largest GEN gaps.

### EVAL-01 Evaluation Studio · `partial`
Evidence: classification suite/run contracts (`evaluation-suite.ts`), Autopsy case-ledger adapter, agent regression gate, CSV/JSON reports; `/evals` Evaluation Studio page (saved autopsy artifacts adapted to suites, coverage + macro metrics, failing-case drilldown table, baseline/candidate comparison, regression gate with tolerance + minimum-coverage controls, other lab artifacts listed without fabricated metrics).
Gaps: suite editor/import UI, per-case drilldown beyond Autopsy domain, retrieval/generation/agent adapters beyond agent suite, judge-with-rubric (pinned model/prompt, agreement reporting), Pareto speed/quality/cost views, CI exit codes.

### AUTOPSY-01 · `partial` (ML domain only)
Evidence: held-out Autopsy in `/app` (synthetic + mapped CSV, 13-classifier API set), saved-artifact linkage, replay without inference; Wrong Prediction Explorer retained.
Gaps: DL/LLM/RAG/agent/vision/RL/generative investigation panels; hypothesis-vs-evidence framing UI; branch-and-rerun loop across domains.

### COPILOT-01 · `partial`
Evidence: `/labs/copilot` deterministic provider-off explainer integrated via #44 (snapshot re-validation at the read boundary, template answers only from recorded fields, refusal to invent metrics, 240-char bound, surface comparison labeled non-metric). Palette discoverable.
Gaps: logistic-regression blobs snapshots only; no workspace-wide context (eval/autopsy links), no confirm-and-run actions, no optional provider/BYOK path (correctly gated), no Navbar/Footer on the page.

### PAPER-01 · `partial` (8 of 8 planned pages ship; depth gaps remain)
Evidence: `/research/attention` (#45) — primary citation (arXiv:1706.03762), Table-1 complexity values, live causal-mask demo from the tiny-transformer fixture, computed challenge, explicit non-replication limitations; `/research/resnet` (#70) — primary citation (arXiv:1512.03385), degradation problem, basic vs bottleneck blocks, computed scalar-Jacobian demo (plain a^L vs residual (1+a)^L gradient multipliers over depth, log chart, prediction prompt + graded challenge), explicit non-replication limits with honest vision-lab linkage (fixed kernels; learned CNN remains a CV gap); `/research/lora` (#71) — primary citation (arXiv:2106.09685), frozen-W + low-rank ΔW mechanism from an exact shared module (planted rank-2 factorization exact vs best rank-1 power-iteration error, 2dr-vs-d² accounting, α/r merging), prediction + challenge, explicit limits (no pretrained model adapted here); remaining five on `codex/p5-papers-rest` — FlashAttention (arXiv:2205.14135: materialized-N² accounting, tile working set, Θ(N²d) vs Θ(N²d²/M) HBM model labeled estimate, online-softmax merge), DDPM (arXiv:2005.11401: linear β schedule, ᾱ_t/SNR curves, forward sampling, closed-form posterior mean with teacher x₀ labeled), DPO (arXiv:2305.18290: implicit rewards from log-ratios, β, exact loss/win-probability, ln2-at-zero-margin check), MoE/Switch (arXiv:2101.03961 + 1701.0658: top-1 softmax routing, capacity factor, E·ΣfᵢPᵢ balance loss over a demo batch), Flow Matching (arXiv:2210.02747: conditional OT paths, constant conditional velocity, midpoint integration exactness at any step count, diffusion/flow-matching/normalizing-flow distinctions, linked to the generative lab section). Each: prediction prompt, graded challenge, explicit non-replication limits, lab-preset linkage.
Gaps: pages are concept-mechanism demonstrations with exact small computations, not trained-model replications (stated per page); agent/RAG/evaluation papers named in §7.4 as later additions have no pages; browser-rendered evidence open.
Next: DL depth workstream (LR schedules, clipping, GRU, normalization) on `codex/p2-dl-depth`.

### LEARN-01 · `partial`
Evidence: `/learn` with sigmoid lesson + graded challenge + local progress (integrated via PR #1); `/resources` curated links; six guided learning paths on /learn (ML-from-scratch, Neural networks, Modern LLMs, RAG engineering, Agent reliability, Model evaluation — 31 steps over shipped lessons/labs/papers only, every href verified against the lab registry + known routes in tests; local step checkmarks with versioned validated storage, per-path progress bars and next-step markers; paths never gate content).
Gaps: concept graph; challenge set from §7.5 table (only sigmoid shipped — paths link existing labs/papers as steps but graded challenges beyond sigmoid remain); progress journeys in browser.

### GALLERY-01 · `deferred` (correctly gated)
No publishing code; §7.6 requires private-run security review first. Do not start before CORE-01 browser evidence + moderation design review.

### ARCH-01…05, MIG-01, COMPUTE-01 · `partial`; production retirement `blocked`
Evidence: ADR-001; `packages/ml-core` extracted (v0.1.61+ wheel lineage in PR #38 body, FastAPI delegates to shared core); `packages/module-registry` single catalog consumed by frontend + Hono; Pyodide worker with pinned wheel + same-origin runtime cache; TF.js/J S-engine registry (`experiment-engine.ts`, `javascript-run-coordinator.ts`); Hono API (`api/`: auth, capabilities, modules, workspace projects/experiments/runs/sync, account delete, OpenAPI; D1/Drizzle + R2 wiring, tests 70/70).
Gaps: §8.2 target packages (`compute`, `schemas`, `storage`, `database`, `visualization`, `ui`, domain cores) do not exist as packages — functionality lives in `frontend/src/lib/*` and `api/src/*`; monorepo/pnpm migration not started (deliberate per §8.2 "introduce boundaries gradually"); several labs still call workers directly rather than through the registry; Pyodide parity evidence is fixture-level, not rendered-browser; remote D1/R2/OAuth evidence absent (local emulation only); **FastAPI/Redis retirement is blocked** on (a) full legacy parity incl. remaining callers, (b) browser/offline/a11y gates, (c) explicit owner approval with rollback — §12 PR #8 must not be started early.

### SEC-01 · `partial`
Evidence: ASGI/upload caps, Hono exact-origin + session ownership, Zod bounds, D1 quota triggers/leases, account-deletion cleanup, synthetic-only agent tools.
Gaps: rendered IDOR/CSRF/SSRF/upload-abuse test evidence against real D1/R2; dependency/secret scanning in CI; complete threat model doc for gallery/providers (not yet built — correctly absent).

### OPS-01 · `planned`
Docker/health exist for legacy stack; no serverless runbooks, rollback drills, or cost dashboards. Needed before any production cutover.

### COST-01 · `partial`
Evidence: lazy Pyodide/JS workers, debounced local runs, cancellation/stale-result guards, bounded sync (25 runs/10 MiB), no slider→cloud calls by design, analytic (not measured) estimates labeled as such.
Gaps: network-trace proof, cold/warm measurement distributions, D1 row/R2 byte accounting from real bindings, hosted-AI budget/kill-switch (no provider path exists yet — correctly disabled by absence).

### QA-01 · `partial`
Evidence at baseline: backend pytest, 54 frontend `test:*` scripts, api 70 tests, worker harnesses. This session ran the suites it touched (all green, commands in PR bodies).
Gaps: consolidated P1 phase gate (full lint/typecheck/build + all suites + browser journeys J01–J17) not yet executed on one revision; Playwright E2E absent; visual-regression gallery absent; a11y automation absent.

### WORK-01 / PRODUCT-01 · `partial`/`planned`
Evidence: PR template used (#38–#42), conventional commits, status ledger. Gaps: consolidated phase PR process still deferred-test based in #38 era — new slices (#40–#42) ran their gates before commit; keep that. No billing/telemetry work (correctly out of scope without owner approval).

## Acceptance journeys (UPDATE.md §15) — honest status

J01 (learner/KNN/wrong-point) `partial` — works in `/app`, browser evidence open · J02 (GD→MLP XOR) `partial` — pieces exist, linked journey untested · J03 (pipeline→notebook) `partial` — PR #37 path, notebook parity fixture-level · J04 (LLM inspect/decode/cache) `partial` — toy fixture only · J05 (RAG chunk/rank/eval) `partial` — BM25 fixed corpus · J06 (agent fail→fix→rerun) `partial` — fixed cases only · J07 (CNN/RL/diffusion inspect) `partial` — fixtures only · J08 (save/fork/compare/publish) `partial` — publish/gallery absent · J09 (modes/themes/mobile/motion) `partial` — PR #40 helps, unverified in browser · J10 (disconnect/cancel/budget) `partial` — local paths designed, fault drills absent · J11 (Copilot) `absent` — branch unintegrated · J12 (paper→challenge) `absent` — PAPER-01 missing · J13 (offline after cache) `partial` — design + SW cache, no rendered proof · J14 (low-device fallback) `partial` — bounds exist, profiles not surfaced · J15 (budget exhaustion) `absent` — no provider path yet · J16 (sync conflict/delete) `partial` — local-emulation tests only · J17 (native vs Pyodide parity + cancel) `partial` — fixture parity, browser cancel unverified.

## Recommended subsequent PR sequence (one testable slice each, stacked on PR #38 head until it merges)

1. `codex/p1-grounded-copilot-refresh` — land deterministic Copilot slice (COPILOT-01/J11).
2. `codex/p5-paper-attention` — first PAPER-01 page reusing transformer preset (J12).
3. `codex/p1-ml02-counterfactuals` — ML-02 gap with Python-core parity pattern.
4. `codex/p3-rag-ingestion` — local document upload lifecycle (RAG-01/J05).
5. `codex/p2-nn-builder-minimal` — layer add/remove with shape validation (DL-01).
6. `codex/p5-svd-pca-bridge` — SVD module linking matrices→PCA/LoRA (MATH-01).
7. `codex/ux-workspace-route` — `/workspace` history/tree over existing store (UX-01/CORE-01, enables GALLERY-01 prerequisites).
8. P1 phase gate branch: full suites + Playwright smoke (J01/J09/J13) + wheel repeat-build + status sync — **before** any FastAPI-retirement discussion (ARCH gate, owner-approved only).

No slice above requires paid resources, GPU, accounts, or provider keys. Gallery, hosted AI, and FastAPI retirement remain explicitly gated.
