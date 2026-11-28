# P2 Neural lab vertical slice

## Scope and evidence

This branch implements a standalone `/labs/neural` page for a bounded XOR experiment. The computation is a real TensorFlow.js model training run in a dedicated browser worker; plots are derived from the worker's current model weights and held-out measurements. Nothing is uploaded or persisted.

| Requirement | Progress | Evidence | Remaining work |
| --- | --- | --- | --- |
| DL-01: browser-local bounded training | Implemented for the XOR starter dataset | `frontend/src/app/labs/neural/training.worker.ts` validates limits, starts the TensorFlow.js CPU backend, streams actual metrics/checkpoints, supports cancellation; `frontend/tests/neural-engine.test.cjs` exercises training, validation loss reduction, and cancellation | Add moons and tabular starter data, checkpoint export/import, and browser-level cancellation/memory verification |
| DL-02: forward pass and backprop inspection | Implemented for a 2-H-1 tanh/sigmoid network | Sample inspector reports real layer values, tensor shapes, binary cross-entropy, analytic chain-rule gradients; test compares per-layer gradient norms against TensorFlow.js autodiff | Extend to selectable architectures and validate exported/imported checkpoint parity |
| MATH-01: numerical validation | Partially implemented | CPU test verifies deterministic fixture/split, measured XOR learning, finite nonzero gradients, and analytic gradient agreement with TensorFlow.js autodiff | Add broader finite-difference checks and multi-seed stability characterization |

## Architectural decisions

- TensorFlow.js 4.22.0 is pinned exactly so the locally exercised CPU implementation and worker report a stable runtime version.
- The page creates a dedicated module worker. Worker bounds are 2–16 hidden units, 10–200 epochs, batch size 4–64, learning rate 0.001–0.3, and 40–512 generated samples.
- XOR points are generated deterministically from a user-visible seed and split by class into disjoint 80/20 train and validation sets. Only training samples are passed to optimizer updates.
- Each epoch reports average binary cross-entropy and accuracy for train and held-out validation data. The decision surface is a 32×32 grid evaluated from the actual model; checkpoints and the displayed surface are kept in tab memory.
- Cancellation is cooperative at batch/epoch boundaries. Tensors, model, and optimizer are disposed in `finally` cleanup.
- TensorFlow.js is loaded by the worker engine rather than the app's shared entry route. No network or paid runtime service is used by this lab.

## Validation run

The Node CPU reference test trains a 4-hidden-unit XOR network for 30 epochs (batch 16, Adam, learning rate 0.08, seed 42). It asserts held-out BCE declines and validation accuracy reaches at least 90%, checks deterministic non-overlapping splits, compares analytic gradient norms to TensorFlow.js autodiff, verifies event metadata, and confirms cancellation at an epoch boundary. Run with `npm run test:neural` from `frontend`.

The Node CPU reference does not replace end-to-end browser validation. The dedicated browser worker bundle, browser GPU backend, mobile performance, and screen-reader behavior remain to be verified in a browser test environment.

## Dependency note

The exact Next.js and eslint-config-next pins were moved from 15.5.19 to 15.5.29 after npm audit identified a critical App Router Server Actions denial-of-service advisory in 15.5.19. No breaking audit fix was applied. After that patch, `npm audit --omit=dev` reports 8 production-tree findings (2 moderate and 6 high, zero critical): axios, fflate, follow-redirects, nanoid, postcss nested under Next, sharp, and source-map-js. Those existing dependency findings remain for a separate scoped review; this branch did not run broad `npm audit fix`. npm also warned that install scripts for core-js and unrs-resolver are not approved in this environment.
