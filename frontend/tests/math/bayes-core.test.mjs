import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectBayes } from "@confluence/math-core/bayes-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("classic screening example: 1% prevalence gives PPV of exactly 1/6", () => {
  const result = inspectBayes(0.01, 0.99, 0.95);
  close(result.pPositive, 0.0099 + 0.0495);
  close(result.ppv, 1 / 6);
  close(result.likelihoodRatioPositive, 19.8);
  close(result.frequencyTable.truePositives, 99);
  close(result.frequencyTable.falsePositives, 495, 1e-9);
  close(result.frequencyTable.falseNegatives, 1, 1e-9);
  close(result.frequencyTable.trueNegatives, 9405, 1e-9);
  const { truePositives, falsePositives, falseNegatives, trueNegatives } = result.frequencyTable;
  const total = truePositives + falsePositives + falseNegatives + trueNegatives;
  close(total, 10_000, 1e-6);
});

test("perfect specificity makes PPV 1 and LR+ infinite (null), posterior odds follow", () => {
  const result = inspectBayes(0.1, 0.99, 1);
  close(result.ppv, 1);
  assert.equal(result.likelihoodRatioPositive, null);
  assert.equal(result.posteriorOddsPositive, null);
  close(result.frequencyTable.falsePositives, 0);
});

test("posterior odds equal prior odds times LR+ (odds form of Bayes)", () => {
  const result = inspectBayes(0.2, 0.9, 0.8);
  close(result.priorOdds, 0.25);
  close(result.likelihoodRatioPositive, 4.5);
  close(result.posteriorOddsPositive, 1.125);
  // Odds form must agree with the probability form: ppv = odds/(1+odds).
  close(result.ppv, result.posteriorOddsPositive / (1 + result.posteriorOddsPositive));
});

test("zero sensitivity gives PPV 0 and finite NPV from specificity alone", () => {
  const result = inspectBayes(0.5, 0, 0.95);
  close(result.ppv, 0);
  close(result.npv, (0.95 * 0.5) / (0.95 * 0.5 + 0.5));
});

test("rejects out-of-range probabilities with explicit errors", () => {
  assert.throws(() => inspectBayes(0, 0.9, 0.9), /greater than 0/);
  assert.throws(() => inspectBayes(1, 0.9, 0.9), /less than 1/);
  assert.throws(() => inspectBayes(0.1, 1.5, 0.9), /at most 1/);
  assert.throws(() => inspectBayes(0.1, 0.9, -0.1), /at least 0/);
  assert.throws(() => inspectBayes(NaN, 0.9, 0.9), /finite/);
});

test("bayes lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/BayesLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/bayes.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<BayesInspection>\("bayes"/u);
  assert.doesNotMatch(component, /inspectBayes\(/u);
  assert.match(worker, /inspectBayes\(request\.prevalence, request\.sensitivity, request\.specificity\)/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 7/u);
  assert.match(engine, /moduleId === "bayes"/u);
});
