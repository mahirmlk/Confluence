import test from "node:test";
import assert from "node:assert/strict";
import { explainDisplayedMetric, getLearningBoundaryTip } from "@confluence/education-core/learning-explanations";

test("metric explanation uses the displayed score without fitting another model", () => {
  const score = 0.875;
  const explanation = explainDisplayedMetric("f1", score);
  assert.equal(explanation.value, score);
  assert.match(explanation.formula, /support-weighted mean of per-class F1/u);
  assert.match(explanation.explanation, /does not refit a model/u);
  assert.match(explanation.explanation, /not generally the harmonic mean/u);
});

test("classifier precision and recall descriptions match weighted multiclass semantics", () => {
  assert.match(explainDisplayedMetric("precision", 0.8).formula, /support-weighted mean of per-class precision/u);
  assert.match(explainDisplayedMetric("recall", 0.8).explanation, /weighted recall equals accuracy/u);
});

test("regression explanations preserve units and R2 baseline semantics", () => {
  assert.match(explainDisplayedMetric("rmse", 2.5).explanation, /target's units/u);
  assert.match(explainDisplayedMetric("r2", -0.2).explanation, /may be negative/u);
});

test("local boundary tips are authored, immediate, and have a safe fallback", () => {
  assert.match(getLearningBoundaryTip("knn", "boundary"), /k nearest training points/u);
  assert.match(getLearningBoundaryTip("unlisted-model", "boundary"), /divides the feature space/u);
  assert.doesNotMatch(getLearningBoundaryTip("knn", "boundary"), /\{k\}/u);
});
