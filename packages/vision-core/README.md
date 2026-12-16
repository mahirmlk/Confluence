# @confluence/vision-core

Vision primitives for the computer-vision lab: grayscale image ops
(convolution/pooling/thresholding components), constrained local image
upload inspection and preprocessing (PNG/JPEG/WebP magic-byte and
dimension caps, metadata-marker detection without reading values,
RGBA→grayscale, crop/resize/normalize/augment), bounding-box geometry
(IoU, per-label NMS, greedy matching evaluation), ViT patch mechanics
(patchify → seeded embedding → positional → single-head attention,
explicitly untrained), and multimodal text↔image retrieval over
authored feature alignment (explicitly not a trained dual encoder).

## Boundary

- **Owns**: `src/image-ops.ts`, `src/image-upload-core.ts`,
  `src/detection-core.mjs`, `src/vit-core.mjs`,
  `src/multimodal-core.mjs` (+ types) — pure deterministic functions
  over plain arrays and bytes.
- **Does not own**: browser file selection, decoding, canvas
  re-encoding, TF.js training engines and workers (CNN,
  segmentation — frontend lab transport), or lab UI. Upload bytes are
  inspected in pure code before the frontend decodes them locally.
  `image-diffusion-core` (generative lab) consumes `vit-core`'s
  fixture generator and moves into generative-core once this
  package boundary is in place.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/vision-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
