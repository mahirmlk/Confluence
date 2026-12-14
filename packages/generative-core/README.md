# @confluence/generative-core

Analytic generative-model cores for the generative lab: exact 1-D
diffusion posteriors and schedules, flow-matching transport,
closed-form VAE ELBO/KL, a four-parameter GAN with measured mode
coverage, classifier-free guidance scores with seeded Langevin
sampling, and sampler-versus-NFE comparison (DDIM vs ancestral).

## Boundary

- **Owns**: `src/diffusion-core.mjs`, `src/diffusion-ui.mjs`,
  `src/flow-core.mjs`, `src/sampler-core.mjs`, `src/vae-core.mjs`,
  `src/gan-core.mjs`, `src/guidance-core.mjs` — pure deterministic
  math over plain arrays with seeded RNGs. Everything is labeled
  analytic/toy in the lab UI; no trained networks live here.
- **Does not own**: lab UI sections and workers (frontend-side).
  `image-diffusion-core.mjs` lives here too (moved after
  vision-core landed); its fixture-generator dependency on
  `vit-core` is rewritten per location by the sync script
  (package-relative in source, frontend-relative in the copy),
  and parity tests normalize that one specifier.

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/generative-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
