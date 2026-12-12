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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-generative-core.cjs` copies
sources into their two frontend homes (run from the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
