# Provider-off grounded Copilot slice

## Scope

This dependent P1 branch adds `/labs/copilot`, a deterministic local explainer for the saved logistic-regression blobs runs currently supported by the guest workspace. It validates each IndexedDB snapshot again at read time because local browser storage can be modified or corrupted.

The selected run context is displayed before the question form. The explanation core can answer only from these recorded fields:

- run ID/title, algorithm, dataset, C, noise, sample count and seed;
- the saved probability grid and plot bounds;
- Pyodide, Python, scikit-learn, scikit-image and NumPy version provenance;
- the fact that this snapshot has no held-out validation, calibration or quality metrics.

The explainer handles regularization, probability-grid summaries, data/runtime provenance, and requests for absent evaluation metrics. It reports unsupported topics as unsupported. Grid averages and run-to-run mean absolute grid change are labeled as surface descriptions, never as accuracy or model quality. The logistic sigmoid and scikit-learn inverse-regularization convention are authored formula context, separated from facts read from the snapshot. The current local preview records scikit-learn 1.6.1; its matching [`LogisticRegression` API reference](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html) describes `C` as inverse regularization strength and states that smaller values mean stronger regularization. The saved run shows its actual runtime version; if the worker pin changes, update this reference and re-check the wording against that pinned version.

## Privacy and safety

- No AI SDK or provider is used. No prompt, run snapshot, or grid is sent to a server.
- Question text is capped at 240 characters, parsed only by a fixed topic matcher, and never interpreted as an instruction or rendered as HTML.
- Questions/answers stay in component memory and are discarded when the page unloads or the selected run changes.
- Invalid snapshots are excluded from answers and reported. A user-confirmed action can clear all guest runs from this browser; export remains available in the ML workspace.
- The answer does not execute an experiment, change a saved run, make a network request, estimate confidence, or invent held-out metrics.

## Validation

From `frontend/`:

```text
node --test tests/workspace/grounded-copilot.test.mjs
exit 0 — 6 passed, 0 failed
node --check src/lib/workspace/grounded-copilot.mjs
exit 0
git diff --check
exit 0
```

Tests cover snapshot validation, C semantics, computed grid summaries, missing-metric refusal, unsupported and injection-like text, character bounds, and compatible/incompatible grid comparisons. Typecheck, Next build, browser IndexedDB behavior, screen-reader/mobile review, and production browser evidence remain unverified because this isolated worktree has no installed dependencies or browser access.

The inherited guest-run workspace suite also passed 4/4 when run with `NODE_PATH` pointing to an already-installed frontend `node_modules` directory. Without that environment variable, the suite cannot load the `typescript` package because this isolated worktree has no local dependencies.

## Remaining COPILOT-01 scope

This is a first provider-off slice, not the full context-aware assistant. It does not yet inspect selected training samples/tensors, cross-domain runs, chart selections, failure cases, references, propose config changes, create evaluations/notebooks, or run the broader fixture suite for link correctness and secret leakage. Optional local/hosted models, explicit cloud consent, Worker-side provider budgets, actions, and kill switches remain unimplemented. Core explanation works without a provider.
