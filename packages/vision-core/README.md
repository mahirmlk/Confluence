# @confluence/vision-core

Vision primitives for the computer-vision lab: grayscale image ops
(convolution/pooling/thresholding components), bounding-box geometry
(IoU, per-label NMS, greedy matching evaluation), ViT patch mechanics
(patchify → seeded embedding → positional → single-head attention,
explicitly untrained), and multimodal text↔image retrieval over
authored feature alignment (explicitly not a trained dual encoder).

## Boundary

- **Owns**: `src/image-ops.ts`, `src/detection-core.mjs`,
  `src/vit-core.mjs`, `src/multimodal-core.mjs` (+ types) — pure
  deterministic functions over plain arrays.
- **Does not own**: TF.js training engines and workers (CNN,
  segmentation — frontend lab transport), lab UI, or uploads.
  `image-diffusion-core` (generative lab) consumes `vit-core`'s
  fixture generator and moves into generative-core once this
  package boundary is in place.

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-vision-core.cjs` copies
sources into `frontend/src/lib/vision/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
