import assert from "node:assert/strict";
import test from "node:test";
import { compareShiftHoldouts } from "../../src/lib/compute/robustness-metrics.ts";

const baseline = [
  { probability: 0.9, is_positive: true },
  { probability: 0.7, is_positive: false },
  { probability: 0.2, is_positive: true },
  { probability: 0.1, is_positive: false },
];
const shifted = [
  { probability: 0.8, is_positive: true },
  { probability: 0.6, is_positive: true },
  { probability: 0.4, is_positive: false },
  { probability: 0.2, is_positive: false },
];

test("shift summaries recompute confusion counts and rates from observed scores", () => {
  const comparison = compareShiftHoldouts(baseline, shifted, 0.5);
  assert.deepEqual([
    comparison.baseline.true_positive,
    comparison.baseline.false_positive,
    comparison.baseline.false_negative,
    comparison.baseline.true_negative,
  ], [1, 1, 1, 1]);
  assert.equal(comparison.shifted.accuracy.value, 0.75);
  assert.equal(comparison.accuracy_delta, 0.25);
  assert.ok(comparison.baseline.accuracy.interval);
});

test("with-replacement shifted rows can omit intervals while preserving descriptive rates", () => {
  const comparison = compareShiftHoldouts(baseline, shifted, 0.5, { shiftedIntervalsApplicable: false });
  assert.equal(comparison.shifted.accuracy.value, 0.75);
  assert.equal(comparison.shifted.accuracy.interval, null);
  assert.ok(comparison.baseline.accuracy.interval);
});

test("zero denominators remain unavailable rather than becoming zero rates", () => {
  const comparison = compareShiftHoldouts(
    [{ probability: 0.4, is_positive: false }],
    [{ probability: 0.4, is_positive: false }],
    0.5,
  );
  assert.equal(comparison.baseline.true_positive_rate.value, null);
  assert.equal(comparison.baseline.precision.value, null);
  assert.equal(comparison.baseline.false_positive_rate.value, 0);
});
