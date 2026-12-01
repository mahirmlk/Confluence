import assert from "node:assert/strict";
import test from "node:test";
import { summarizeFairnessHoldout, wilson95 } from "../../src/lib/compute/fairness-metrics.ts";

test("Wilson interval reports measured uncertainty and bounds the estimate", () => {
  const interval = wilson95(5, 10);
  assert.ok(interval);
  assert.ok(interval.lower < 0.5 && interval.upper > 0.5);
  assert.ok(interval.lower >= 0 && interval.upper <= 1);
  assert.equal(wilson95(0, 0), null);
});

test("group summaries recompute confusion rates from holdout scores at the selected threshold", () => {
  const rows = [
    { probability: 0.9, is_positive: true, group_code: 0 },
    { probability: 0.7, is_positive: false, group_code: 0 },
    { probability: 0.2, is_positive: true, group_code: 0 },
    { probability: 0.1, is_positive: false, group_code: 0 },
    { probability: 0.9, is_positive: true, group_code: 1 },
    { probability: 0.4, is_positive: false, group_code: 1 },
    { probability: 0.6, is_positive: true, group_code: 1 },
    { probability: 0.2, is_positive: false, group_code: 1 },
  ];
  const summary = summarizeFairnessHoldout(rows, 0.5);
  assert.deepEqual(summary.groups.map((group) => [group.count, group.true_positive, group.false_positive, group.false_negative, group.true_negative]), [
    [4, 1, 1, 1, 1],
    [4, 2, 0, 0, 2],
  ]);
  assert.equal(summary.groups[0].selection_rate.value, 0.5);
  assert.equal(summary.groups[1].selection_rate.value, 0.5);
  assert.equal(summary.selection_rate_difference, 0);
  assert.ok(summary.groups[0].true_positive_rate.interval);
});

test("undefined group rates remain unavailable when the denominator has no observations", () => {
  const summary = summarizeFairnessHoldout([
    { probability: 0.9, is_positive: true, group_code: 0 },
    { probability: 0.2, is_positive: true, group_code: 0 },
  ], 0.5);
  assert.equal(summary.groups[0].false_positive_rate.value, null);
  assert.equal(summary.groups[0].false_positive_rate.interval, null);
  assert.equal(summary.groups[1].selection_rate.value, null);
  assert.equal(summary.selection_rate_difference, null);
});
