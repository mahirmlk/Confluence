import assert from "node:assert/strict";
import test from "node:test";
import {
  groupedAuc,
  summarizeFairnessFrontier,
  sweepFairnessThresholds,
} from "@confluence/compute-core/fairness-metrics";

const row = (probability, isPositive, group_code) => ({ probability, is_positive: isPositive, group_code });

test("groupedAuc: perfect separation = 1, reversed = 0, ties = 0.5, missing class = null", () => {
  const perfect = [
    row(0.9, true, 0), row(0.8, true, 0), row(0.2, false, 0), row(0.1, false, 0),
  ];
  assert.equal(groupedAuc(perfect, 0), 1);
  const reversed = [
    row(0.1, true, 0), row(0.2, true, 0), row(0.8, false, 0), row(0.9, false, 0),
  ];
  assert.equal(groupedAuc(reversed, 0), 0);
  const tied = [
    row(0.5, true, 0), row(0.5, false, 0), row(0.5, true, 0), row(0.5, false, 0),
  ];
  assert.equal(groupedAuc(tied, 0), 0.5);
  assert.equal(groupedAuc(perfect, 1), null);
});

test("sweep reproduces hand-computed group TPRs and accuracy at threshold 0.5", () => {
  const rows = [
    // group 0: 2 pos (0.9, 0.4), 2 neg (0.6, 0.1)
    row(0.9, true, 0), row(0.4, true, 0), row(0.6, false, 0), row(0.1, false, 0),
    // group 1: 2 pos (0.8, 0.7), 2 neg (0.3, 0.2)
    row(0.8, true, 1), row(0.7, true, 1), row(0.3, false, 1), row(0.2, false, 1),
  ];
  const sweep = sweepFairnessThresholds(rows, [0.5]);
  assert.equal(sweep.length, 1);
  const [point] = sweep;
  // At 0.5: group0 TPR = 1/2 (0.9 only; 0.4 missed, neg 0.6 false-positives), group1 TPR = 2/2.
  assert.equal(point.true_positive_rates[0], 0.5);
  assert.equal(point.true_positive_rates[1], 1);
  assert.equal(point.equal_opportunity_gap, 0.5);
  // Correct: g0 TP1+TN1=2, g1 TP2+TN2=4 -> 6/8.
  assert.equal(point.overall_accuracy, 0.75);
});

test("frontier summary finds small-gap threshold within accuracy tolerance and null cases", () => {
  const rows = [
    // group 0 positives score lower than group 1 positives but separable
    row(0.55, true, 0), row(0.45, true, 0), row(0.2, false, 0), row(0.1, false, 0),
    row(0.95, true, 1), row(0.85, true, 1), row(0.3, false, 1), row(0.15, false, 1),
  ];
  const summary = summarizeFairnessFrontier(rows);
  assert.equal(summary.auc_by_group[0], 1);
  assert.equal(summary.auc_by_group[1], 1);
  // At 0.5: g0 TPR = 1/2 (0.55 yes, 0.45 no), g1 TPR = 1 -> gap 0.5.
  assert.equal(summary.at_default.equal_opportunity_gap, 0.5);
  // A lower threshold (<=0.45) equalizes TPR at 1.0 with accuracy still maximal.
  assert.ok(summary.best_equal_opportunity, "expected a within-tolerance zero-gap threshold");
  assert.equal(summary.best_equal_opportunity.equal_opportunity_gap, 0);
  assert.ok(summary.best_equal_opportunity.threshold <= 0.45);
  assert.ok(summary.best_equal_opportunity.overall_accuracy >= 1 - summary.accuracy_tolerance);

  const empty = summarizeFairnessFrontier([]);
  assert.deepEqual(empty.auc_by_group, [null, null]);
  assert.equal(empty.best_equal_opportunity, null);
});

test("sweep default grid has 21 points from 0 to 1", () => {
  const rows = [row(0.9, true, 0), row(0.1, false, 1)];
  const sweep = sweepFairnessThresholds(rows);
  assert.equal(sweep.length, 21);
  assert.equal(sweep[0].threshold, 0);
  assert.equal(sweep[20].threshold, 1);
});
