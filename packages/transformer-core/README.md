# @confluence/transformer-core

The teaching-transformer fixture and its adapters: the hand-authored
deterministic tiny transformer (tokenizer, embeddings, attention,
MLP, unembedding — explicitly not pretrained), LoRA factor math
against its MLP input matrix, the transformer experiment contract,
and bounded SFT/DPO fixture training over the 16 trainable W1
entries (finite-difference gradients, honest measured deltas).

## Boundary

- **Owns**: `src/tiny-transformer.ts`, `src/lora-adapter.ts`,
  `src/experiment.ts`, `src/sft-dpo-training.ts`.
- **Does not own**: token sampling (`sampling.mjs` lives in
  `@confluence/llm-core`, which depends on this fixture; its
  frontend copy stays beside this package in `lib/transformer/`),
  the microscope UI/worker, or any pretrained-model path
  (tracked LLM work).

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-transformer-core.cjs` copies
sources into `frontend/src/lib/transformer/` (wired into the
frontend `predev`/`prebuild`/`prestart` hooks). Parity is enforced
by tests in this package and in the frontend suite. When the pnpm
workspace migration lands, imports switch to package specifiers
and the sync copies are deleted.
