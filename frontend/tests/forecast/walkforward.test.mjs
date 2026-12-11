import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { generateSyntheticSeries } from "../../src/lib/forecast/baselines.mjs";
import { runWalkForwardEvaluation } from "../../src/lib/forecast/walkforward.mjs";

function seededSeries() {
  return generateSyntheticSeries({
    length: 240, period: 12, trainingFraction: 0.7, seed: 7,
    level: 10, trendPerStep: 0.05, seasonalAmplitude: 2, noiseStd: 0.5,
  }).values;
}

test("walk-forward folds are leakage-free: intervals only after 8 prior residuals", () => {
  const result = runWalkForwardEvaluation(seededSeries(), { period: 12 });
  assert.equal(result.initialTrain, 120);
  assert.equal(result.folds.length, 120);
  assert.equal(result.folds.findIndex((fold) => fold.intervals.naive !== null), 8);
  for (const fold of result.folds) {
    assert.ok(Number.isFinite(fold.predictions.naive));
    assert.equal(fold.predictions.seasonalNaive, seededSeries()[fold.index - 12]);
  }
});

test("measured coverage lands near the nominal 90% on the seeded series, MAE finite", () => {
  const result = runWalkForwardEvaluation(seededSeries(), { period: 12 });
  for (const method of result.methods) {
    const metrics = result.metrics[method];
    assert.ok(Number.isFinite(metrics.mae) && metrics.mae > 0, `${method} mae`);
    assert.ok(metrics.coverage >= 0.75 && metrics.coverage <= 1, `${method} coverage ${metrics.coverage}`);
    assert.ok(metrics.meanIntervalWidth > 0);
  }
  // Deterministic.
  assert.deepEqual(runWalkForwardEvaluation(seededSeries(), { period: 12 }).metrics, result.metrics);
});

test("walk-forward rejects short series and bad windows", () => {
  assert.throws(() => runWalkForwardEvaluation([1, 2, 3]), /24-5000/);
  assert.throws(() => runWalkForwardEvaluation(seededSeries(), { period: 1 }), /period/);
  assert.throws(() => runWalkForwardEvaluation(seededSeries(), { initialTrain: 5 }), /Initial training window/);
  assert.throws(() => runWalkForwardEvaluation(seededSeries(), { intervalQuantile: 0.4 }), /quantile/);
  const withNaN = seededSeries();
  withNaN[10] = Number.NaN;
  assert.throws(() => runWalkForwardEvaluation(withNaN), /finite/);
});

test("forecast lab renders the walk-forward section over its displayed series", () => {
  const lab = fs.readFileSync(new URL("../../src/app/labs/forecasting/ForecastLab.tsx", import.meta.url), "utf8");
  assert.match(lab, /runWalkForwardEvaluation\(result\.series/u);
  assert.match(lab, /walkforward-title/u);
  assert.match(lab, /Interval coverage/u);
});
