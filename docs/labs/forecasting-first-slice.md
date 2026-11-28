# ML-04 forecasting first slice

## Scope

This branch adds `/labs/forecasting`, a bounded local comparison of three transparent forecast baselines over a deterministic synthetic series. It is a partial ML-04 implementation. No external dataset, trained neural model, hosted service, or anomaly score is used.

The generated series is:

\[
y_t = \ell + bt + A\sin(2\pi t/m) + \sigma\epsilon_t,\qquad \epsilon_t\sim\mathcal{N}(0,1)
\]

where `ell` is the level, `b` is trend per time step, `A` is seasonal amplitude, `m` is the period, `sigma` is noise standard deviation, and a seeded pseudo-random stream drives Box–Muller normal samples.

## Evaluation boundary and methods

For configured length `N` and training fraction `r`, the split is `T = floor(Nr)`. Indices `[0,T)` are training and `[T,N)` are holdout. The series is never shuffled.

- **Naive:** repeats the final observed training value across the entire holdout horizon.
- **Seasonal naive:** repeats the last complete training cycle across the holdout horizon. It does not feed observed holdout values back into later predictions.
- **Linear trend:** fits `y_t = a + bt` by ordinary least squares using training values only, then extrapolates to holdout indices.

These are single fixed-origin baselines, not walk-forward folds. Every method predicts the same holdout points. All metrics are computed only on that holdout.

## Metrics

- `MAE = mean(|y - y_hat|)`.
- `RMSE = sqrt(mean((y - y_hat)^2))`.
- `sMAPE = mean(200 |y - y_hat| / (|y| + |y_hat|))` in percent. If both values are zero, that point contributes 0%; no epsilon is added.

The metrics describe the selected seeded synthetic split. They do not establish that a method is generally superior. The series has no injected anomalies and does not imply real-world forecasting performance.

## Bounds and remaining work

- Series length: 48–240; period: 2–24; training fraction: 0.60–0.85; integer seed: 0–2,147,483,647.
- Level, trend, amplitude, and noise are finite and capped. Training must contain at least two full seasonal cycles.
- Each run computes at most 240 synthetic values and three prediction arrays.

Anomaly detection, walk-forward evaluation, prediction intervals, real-data import, holiday/known-future covariates, and richer forecast models are deferred. Browser, screen-reader, mobile, and full Next production build review remain outstanding because this isolated worktree has no installed dependencies or reachable browser.

## Validation

From `frontend/`:

```text
node --test tests/forecast/baselines.test.mjs
exit 0 — 7 passed, 0 failed
```

Fixtures verify hand-computed MAE/RMSE/sMAPE, the exact OLS line, each baseline's holdout predictions, future-data noninterference, deterministic generation, input caps, and zero/zero sMAPE handling.

Reference: [scikit-learn 1.6.1 `TimeSeriesSplit`](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html). This first slice uses one chronological holdout rather than that class or repeated folds.
