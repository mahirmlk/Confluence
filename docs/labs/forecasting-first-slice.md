# ML-04 forecasting first slice

## Scope

This branch adds `/labs/forecasting`, a bounded local comparison of three transparent forecast baselines and a separate seasonal-residual anomaly exercise over a deterministic synthetic series. It is a partial ML-04 implementation. No external dataset, trained neural model, or hosted service is used.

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

The metrics describe the selected seeded synthetic split. They do not establish that a method is generally superior. The forecast comparison continues to use the unmodified seeded series; a separate anomaly experiment can add one labeled impulse to a copy of its holdout.

## Seasonal residual anomaly experiment

The anomaly panel starts from the same forecast series and inserts one positive impulse at the midpoint of the chronological holdout. It never edits the forecast result or source series. The fixed-origin seasonal-naive baseline repeats the final complete training cycle across the holdout. Training calibration residuals are `y[t] - y[t - period]` for `period ≤ t < splitIndex`; their median and MAD are computed only from training values.

For a holdout observation, its residual is compared with the corresponding value from the repeated training cycle. Its score is `abs(residual - trainingResidualMedian) / (1.4826 × trainingResidualMAD)`. `1.4826 × MAD` is the normal-consistent robust scale. When that scale is zero up to floating-point tolerance, a residual at the training median scores `0`, and any different residual scores `∞`; no arbitrary epsilon is introduced. A score at or above the user threshold is flagged. Threshold changes reclassify the same measured scores.

The experiment reports a score histogram and counts against the single injected ground-truth point: TP, FP, FN, precision and recall. Those metrics describe this synthetic fixture only. The fixed seasonal baseline can flag trend or seasonal changes as unusual residuals; a flag does not explain cause or establish data error. This is a teaching baseline, not a production detector or a real-world quality estimate.

## Bounds and remaining work

- Series length: 48–240; period: 2–24; training fraction: 0.60–0.85; integer seed: 0–2,147,483,647.
- Level, trend, amplitude, and noise are finite and capped. Training must contain at least two full seasonal cycles.
- Each run computes at most 240 synthetic values and three prediction arrays.
- The route offers a seasonal default and a contrasting high-noise/weak-seasonality preset, reset-and-rerun control, and a prediction challenge graded from the displayed run's actual MAE values.
- SVG charts have text alternatives, exact metric tables accompany the forecasts, and the derivation, units, one-run caveats, injected label, and zero-MAD semantics are stated beside their computed evidence.

Walk-forward evaluation, prediction intervals, real-data import, holiday/known-future covariates, richer forecast models, and additional detector families remain open. Browser, screen-reader, mobile, and full Next production build review remain outstanding because this isolated worktree has no installed dependencies or reachable browser.

## Validation

From `frontend/`:

```text
npm run test:forecast
exit 0 — 14 passed, 0 failed (forecast/anomaly core and route/UI contracts)
```

Fixtures verify hand-computed MAE/RMSE/sMAPE, the exact OLS line, each baseline's holdout predictions, future-data noninterference, deterministic generation, input caps, and zero/zero sMAPE handling. Anomaly fixtures verify a known injected point, training-only center/scale, zero-MAD behavior, future-observation noninterference, threshold-dependent detection counts, and input bounds. Route/UI contracts verify real route composition, rendered metric/source contracts, presets/reset/challenge, and explicit anomaly limitations. Full browser, screen-reader, keyboard and mobile checks remain unverified.

Reference: [scikit-learn 1.6.1 `TimeSeriesSplit`](https://scikit-learn.org/1.6/modules/generated/sklearn.model_selection.TimeSeriesSplit.html). This first slice uses one chronological holdout rather than that class or repeated folds.
