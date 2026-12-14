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

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/transformer-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
