# @confluence/llm-core

LLM teaching primitives: the byte-level BPE tokenizer with merge
learning and position encodings (sinusoidal/rotary comparisons),
sampling controls (temperature/top-k/top-p/repetition shaping and
seeded distribution sampling), seeded token sampling over the tiny
transformer fixture, and analytic inference-efficiency accounting
(KV-cache/precision estimates, labeled as estimates).

## Boundary

- **Owns**: `src/tokenizer-core.mjs`, `src/tokenizer-experiment.mjs`,
  `src/sampling-controls.mjs`, `src/inference-efficiency.mjs`,
  `src/sampling.mjs` (+ types). `sampling.mjs` depends on the
  transformer fixture (`@confluence/transformer-core`); the sync
  script rewrites that import (and the sampling-controls import)
  per location — package-relative in source, frontend-relative in
  the copy.
- **Does not own**: lab UI/workers, the embedding explorer's
  authored vectors (vision-adjacent teaching data), or any
  pretrained-model path (tracked LLM work behind these interfaces).

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-llm-core.cjs` copies sources
into `frontend/src/lib/llm/` and `frontend/src/lib/transformer/`
(wired into the frontend `predev`/`prebuild`/`prestart` hooks).
Parity is enforced by tests in this package and in the frontend
suite. When the pnpm workspace migration lands, imports switch to
package specifiers and the sync copies are deleted.
