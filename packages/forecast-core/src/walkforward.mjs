import { fitLinearTrend } from "./baselines.mjs";

/**
 * Expanding-window walk-forward evaluation: one-step-ahead forecasts refit
 * at every origin using only past values. Prediction intervals come from
 * the empirical quantile of absolute one-step residuals observed strictly
 * before the current origin (expanding, leakage-free); coverage is measured
 * against the held-out actuals, never assumed.
 */

const METHODS = ["naive", "seasonalNaive", "linearTrend"];
const MIN_INTERVAL_RESIDUALS = 8;

function quantile(sorted, q) {
  if (sorted.length === 0) return null;
  const position = (sorted.length - 1) * q;
  const lower = Math.floor(position);
  const upper = Math.ceil(position);
  if (lower === upper) return sorted[lower];
  return sorted[lower] + (sorted[upper] - sorted[lower]) * (position - lower);
}

function validateOptions(options, seriesLength) {
  const period = options.period ?? 12;
  const initialTrain = options.initialTrain ?? Math.max(24, Math.floor(seriesLength / 2));
  const intervalQuantile = options.intervalQuantile ?? 0.9;
  if (!Number.isInteger(period) || period < 2 || period > 365) {
    throw new RangeError("Seasonal period must be an integer between 2 and 365.");
  }
  if (!Number.isInteger(initialTrain) || initialTrain < period + 2 || initialTrain >= seriesLength) {
    throw new RangeError("Initial training window must cover at least one full season plus two points and leave folds to evaluate.");
  }
  if (!(intervalQuantile > 0.5 && intervalQuantile <= 0.99)) {
    throw new RangeError("Interval quantile must be between 0.5 (exclusive) and 0.99.");
  }
  return { period, initialTrain, intervalQuantile };
}

/**
 * @param {number[]} series finite observed series (chronological)
 * @param {{period?: number, initialTrain?: number, intervalQuantile?: number}} [options]
 */
export function runWalkForwardEvaluation(series, options = {}) {
  if (!Array.isArray(series) || series.length < 24 || series.length > 5000 || !series.every(Number.isFinite)) {
    throw new RangeError("Walk-forward evaluation needs 24-5000 finite series values.");
  }
  const { period, initialTrain, intervalQuantile } = validateOptions(options, series.length);
  const folds = [];
  const residuals = { naive: [], seasonalNaive: [], linearTrend: [] };
  const squaredErrors = { naive: [], seasonalNaive: [], linearTrend: [] };
  const coverageHits = { naive: 0, seasonalNaive: 0, linearTrend: 0 };
  const coverageCounts = { naive: 0, seasonalNaive: 0, linearTrend: 0 };
  const intervalWidths = { naive: [], seasonalNaive: [], linearTrend: [] };

  for (let origin = initialTrain; origin < series.length; origin += 1) {
    const train = series.slice(0, origin);
    const actual = series[origin];
    const trend = fitLinearTrend(train);
    const predictions = {
      naive: train[train.length - 1],
      seasonalNaive: train[train.length - period],
      linearTrend: trend.intercept + trend.slope * origin,
    };
    const intervals = {};
    for (const method of METHODS) {
      const prior = residuals[method];
      if (prior.length >= MIN_INTERVAL_RESIDUALS) {
        const sorted = [...prior].sort((a, b) => a - b);
        const halfWidth = quantile(sorted, intervalQuantile);
        const lo = predictions[method] - halfWidth;
        const hi = predictions[method] + halfWidth;
        intervals[method] = [lo, hi];
        coverageCounts[method] += 1;
        if (actual >= lo && actual <= hi) coverageHits[method] += 1;
        intervalWidths[method].push(hi - lo);
      } else {
        intervals[method] = null;
      }
      const error = actual - predictions[method];
      residuals[method].push(Math.abs(error));
      squaredErrors[method].push(error * error);
    }
    folds.push({ index: origin, actual, predictions, intervals });
  }

  const metrics = {};
  for (const method of METHODS) {
    const absolute = residuals[method];
    metrics[method] = {
      mae: absolute.reduce((sum, v) => sum + v, 0) / absolute.length,
      rmse: Math.sqrt(squaredErrors[method].reduce((sum, v) => sum + v, 0) / squaredErrors[method].length),
      coverage: coverageCounts[method] > 0 ? coverageHits[method] / coverageCounts[method] : null,
      coverageCount: coverageCounts[method],
      meanIntervalWidth: intervalWidths[method].length > 0
        ? intervalWidths[method].reduce((sum, v) => sum + v, 0) / intervalWidths[method].length
        : null,
    };
  }
  return {
    evaluation: "expanding-window one-step-ahead walk-forward; every fit and every interval uses only values before its origin",
    methods: METHODS,
    initialTrain,
    period,
    intervalQuantile,
    folds,
    metrics,
  };
}

export const WALK_FORWARD_LIMITS = Object.freeze({
  minSeriesLength: 24,
  maxSeriesLength: 5000,
  minIntervalResiduals: MIN_INTERVAL_RESIDUALS,
});
