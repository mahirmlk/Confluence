import assert from "node:assert/strict";
import test from "node:test";
import {
  runAnomalyExperiment,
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

test("seasonal residual detector catches a holdout impulse with exact zero-MAD semantics", () => {
  const stableConfig = { ...config, level: 2, trendPerStep: 0, seasonalAmplitude: 0, noiseStd: 0 };
  const values = runForecastExperiment(stableConfig).series;
  const original = values.slice();
  const result = runAnomalyExperiment(values, stableConfig, { threshold: 4, impulseMagnitude: 12 });

  assert.deepEqual(values, original, "injection does not mutate the source series");
  assert.equal(result.scores.length, values.length - result.splitIndex);
  assert.equal(result.training.count, result.splitIndex - stableConfig.period);
  assert.equal(result.training.median, 0);
  assert.ok(result.training.mad < 1e-12);
  assert.equal(result.training.robustScale, 0, "round-off-sized MAD is treated as a zero scale");
  assert.equal(result.scores.filter((point) => point.injected).length, 1);
  assert.equal(result.scores.filter((point) => point.detected && !point.injected).length, 0);
  assert.equal(result.metrics.truePositive, 1);
  assert.equal(result.metrics.falsePositive, 0);
  assert.equal(result.metrics.falseNegative, 0);
  assert.equal(result.metrics.precision, 1);
  assert.equal(result.metrics.recall, 1);
  assert.equal(result.scores.find((point) => point.injected).score, Number.POSITIVE_INFINITY);
  assert.match(result.evaluation, /training data only/);
});

test("holdout scoring does not use later holdout observations to fit its baseline", () => {
  const values = runForecastExperiment(config).series;
  const changedFuture = values.slice();
  const splitIndex = Math.floor(config.length * config.trainingFraction);
  changedFuture.fill(500, splitIndex + 1);
  const baselineRun = runAnomalyExperiment(values, config);
  const futureChangedRun = runAnomalyExperiment(changedFuture, config);

  assert.equal(futureChangedRun.training.median, baselineRun.training.median);
  assert.equal(futureChangedRun.training.mad, baselineRun.training.mad);
  assert.equal(futureChangedRun.scores[0].baseline, baselineRun.scores[0].baseline);
  assert.equal(futureChangedRun.scores[0].score, baselineRun.scores[0].score);
  assert.deepEqual(futureChangedRun.scores.map((point) => point.index), baselineRun.scores.map((point) => point.index));
});

test("threshold changes the actual classification counts without changing computed scores", () => {
  const values = runForecastExperiment(config).series;
  const low = runAnomalyExperiment(values, config, { threshold: 1, impulseMagnitude: 12 });
  const high = runAnomalyExperiment(values, config, { threshold: 10, impulseMagnitude: 12 });
  assert.deepEqual(low.scores.map((point) => point.score), high.scores.map((point) => point.score));
  assert.ok(low.metrics.truePositive + low.metrics.falsePositive >= high.metrics.truePositive + high.metrics.falsePositive);
});

test("anomaly detector validates score controls and series shape", () => {
  const values = runForecastExperiment(config).series;
  assert.throws(() => runAnomalyExperiment(values, config, { threshold: 0 }), /threshold/);
  assert.throws(() => runAnomalyExperiment(values, config, { impulseMagnitude: 1001 }), /magnitude/);
  assert.throws(() => runAnomalyExperiment(values.slice(1), config), /matching finite series/);
});
