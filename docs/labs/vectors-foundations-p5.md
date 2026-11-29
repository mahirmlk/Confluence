# Vector foundations slice (P5 / MATH-01)

This slice adds `/labs/foundations/vectors`, an interactive two-dimensional lesson for vector dot product, cosine similarity, angle, Euclidean distance, projection, and orthogonal remainder. All displayed values and the SVG geometry are computed from the current controls in the browser; no model or API is involved.

## Numerical contract

- Inputs are two finite 2D vectors with components bounded to `[-5, 5]`.
- Dot product is `a₁b₁ + a₂b₂`; Euclidean norm uses `hypot`; distance is `‖a − b‖`.
- Cosine is the normalized dot product, clamped only to its mathematical range `[-1, 1]` for floating-point roundoff. It is `null` if either vector has length at most `1e-12`.
- `proj_b(a) = ((a · b)/(b · b)) b`; projection and its remainder are `null` when `b` is effectively zero. A zero source projected onto a nonzero target yields the zero vector.
- Computations retain JavaScript double precision; only rendered values are rounded. Challenge grading uses the unrounded dot product.

## Validation evidence

From `frontend/`:

```text
node --test tests/math/vector-core.test.mjs tests/search-palette-contract.test.cjs
exit 0 — 8 passed, 0 failed
npm run typecheck -- --pretty false
exit 0
npm run build
exit 0 — 29 static page entries include /labs/foundations/vectors
```

The production build used a temporary junction to the existing local `node_modules`; Next completed compilation and prerendering but warned that it could not copy the junction into `.next/standalone/node_modules`. This warning is specific to the isolated dependency link; run a clean worktree build with a physical dependency installation before release. Browser/mobile and screen-reader review remain unavailable here.

## Remaining MATH-01 scope

This is only the vector similarity/projection entry point. Matrix transforms, eigenvalues/SVD/PCA, calculus/Jacobian/Hessian, computation graphs, probability and Bayes, statistics/sampling, optimization trajectories, and entropy/KL lessons are not implemented by this slice.
