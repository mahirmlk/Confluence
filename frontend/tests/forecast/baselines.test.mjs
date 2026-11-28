import assert from "node:assert/strict";
import test from "node:test";
import {
  forecastBaselines,
  forecastMetrics,
  fitLinearTrend,
  runForecastExperiment,
} from "../../src/lib/forecast/baselines.mjs";

const config = {
  length: 48,
  period: 4,
  trainingFraction: 0.75,
  seed: 7,
  level: 10,
  trendPerStep: 0.25,
  seasonalAmplitude: 2,
  noiseStd: 0.4,
};

test("MAE, RMSE and sMAPE match a hand-computed fixture", () => {
  const metrics = forecastMetrics([0, 2, -2], [0, 1, -4]);
  assert.equal(metrics.count, 3);
  assert.equal(metrics.mae, 1);
  assert.ok(Math.abs(metrics.rmse - Math.sqrt(5 / 3)) < 1e-12);
  assert.ok(Math.abs(metrics.smapePercent - (400 / 9)) < 1e-12);
  assert.match(metrics.smapeZeroZeroContribution, /0%/);
});

test("sMAPE defines a zero contribution for a matching zero pair", () => {
  const metrics = forecastMetrics([0, 0], [0, 0]);
  assert.equal(metrics.mae, 0);
  assert.equal(metrics.rmse, 0);
  assert.equal(metrics.smapePercent, 0);
});

test("OLS trend is fitted exactly from the training values", () => {
  assert.deepEqual(fitLinearTrend([1, 3, 5, 7]), { slope: 2, intercept: 1 });
});

test("all baselines use a strict chronological fixed-origin holdout", () => {
  const values = Array.from({ length: 48 }, (_, index) => index);
  const result = forecastBaselines(values, config);
  assert.equal(result.splitIndex, 36);
  assert.deepEqual(result.training, values.slice(0, 36));
  assert.deepEqual(result.actual, values.slice(36));
  assert.deepEqual(result.predictions.naive, Array(12).fill(35));
  assert.deepEqual(result.predictions.seasonalNaive, [32, 33, 34, 35, 32, 33, 34, 35, 32, 33, 34, 35]);
  assert.match(result.evaluation, /training values only/);
});

test("changing holdout observations cannot change predictions fitted from training", () => {
  const values = Array.from({ length: 48 }, (_, index) => index);
  const changed = values.slice();
  changed.fill(999, 36);
  const first = forecastBaselines(values, config);
  const second = forecastBaselines(changed, config);
  assert.deepEqual(second.predictions, first.predictions);
  assert.notDeepEqual(second.actual, first.actual);
});

test("seeded synthetic data and experiment output are reproducible and bounded", () => {
  const first = runForecastExperiment(config);
  const second = runForecastExperiment(config);
  assert.deepEqual(first, second);
  assert.equal(first.series.length, config.length);
  assert.equal(first.actual.length, 12);
  assert.match(first.source, /synthetic trend/);
  assert.match(first.provenance, /no external dataset/);
  assert.throws(() => runForecastExperiment({ ...config, length: 10 }), /Series length/);
  assert.throws(() => runForecastExperiment({ ...config, period: 20 }), /two full seasonal cycles/);
});

test("metric input must be finite and paired", () => {
  assert.throws(() => forecastMetrics([], []), /non-empty/);
  assert.throws(() => forecastMetrics([1], [1, 2]), /matching/);
  assert.throws(() => forecastMetrics([Number.NaN], [1]), /finite/);
});
