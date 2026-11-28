# P1 interactive learning path: score, probability, decision

## Scope

This branch adds `/learn`, a local formula lesson and first `LEARN-01`/`MATH-01` slice. The single module progressively introduces a linear score, computes the logistic sigmoid, separates probability from a decision threshold, and checks one numeric answer. It does not train a model, read a dataset, call a provider, or claim predictive performance.

## Computation and contract

- The displayed curve evaluates `σ(z) = 1 / (1 + exp(-z))` at 81 evenly spaced points from `z=-8` to `z=8`; the core supports a bounded score from −12 to 12 and uses a numerically stable form for negative values.
- For a selected threshold `t`, the shown decision is `ŷ = 1[p ≥ t]`. Moving `t` recomputes the class decision while the probability for the current `z` stays fixed.
- The challenge asks for `σ(1)`, approximately `0.7310586`. Answers from 0 through 1 are graded with absolute tolerance 0.002. Invalid or nonfinite values are rejected; attempts and completion are computed locally.
- The SVG and native range inputs work without animation. The score and threshold sliders support keyboard operation; a live text result states the current score, probability and predicted class. No chart library is loaded.

## Local progress

Progress uses `localStorage` key `confluence.learn.progress.v1` and schema version 1, storing only the completed lesson ID, bounded attempt count and update time. Reads validate versions, IDs, counts and consistency. Invalid data is not overwritten implicitly. The learner can clear it explicitly; denied storage leaves the lesson usable in memory.

## References

- NIST Dataplot, [LOGCDF: standard logistic cumulative distribution function](https://www.itl.nist.gov/div898/software/dataplot/refman2/ch8/logcdf.pdf), Eq. 8-261.
- scikit-learn 1.6.1, [LogisticRegression API](https://scikit-learn.org/1.6/modules/generated/sklearn.linear_model.LogisticRegression.html), for classifier implementation context and `predict_proba`. This formula lesson is independent of a fitted scikit-learn run.

## Validation evidence and limits

From `frontend/`:

```text
node --test tests/learn/sigmoid-lesson.test.mjs
exit 0 — 6 passed, 0 failed
node --check src/lib/learn/sigmoid-lesson.mjs
exit 0
git diff --check
exit 0
```

The focused suite checks known sigmoid values, stable bounds, threshold semantics, curve monotonicity and size limits, answer tolerance and rejection, and versioned progress read/write/clear/corruption/storage-denial handling. Full Next typecheck/build and browser/accessibility review remain unverified because this isolated worktree has no installed frontend dependencies or accessible local browser.

A targeted TypeScript check of the new lesson route and its imported local metadata/types completed with exit 0 using a temporary config that referenced the root worktree's installed TypeScript/React/Next packages. The temporary config was removed; this is not a full production typecheck or Next build.

This first module does not provide a broader concept graph, lesson sequencing, richer challenge types, exported progress, or cross-device sync. Progress is a convenience record, not an assessment credential.
