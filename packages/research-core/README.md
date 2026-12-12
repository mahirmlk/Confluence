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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-research-core.cjs` copies
sources into `frontend/src/lib/research/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
