# @confluence/research-core

Paper-mechanics math kernels behind the paper study pages: DDPM
beta schedules, alpha-bar and posterior means (`ddpm-math.ts`), DPO
loss/implicit rewards (`dpo-math.ts`), FlashAttention MAC/HBM cost
model and online-softmax block merging (`flash-attention-math.ts`),
conditional flow-matching paths and midpoint integration
(`flow-matching-math.ts`), LoRA factor/merge matrix math
(`lora-math.ts`), MoE top-1 routing and load-balancing loss
(`moe-math.ts`), and residual gradient traces
(`residual-gradients.ts`).

## Boundary

- **Owns**: every module under `src/` — pure deterministic math
  with no imports.
- **Does not own**: paper lab pages, workers, and visualizations
  that present these kernels (frontend-side), or the implemented
  generative/transformer labs themselves (their own packages).

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/research-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
