import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  CHALLENGE_IDS,
  computeShiftStats,
  evaluateRetrievalChallenge,
  gradeGradientChallenge,
  gradeInferenceChallenge,
  gradeShiftChallenge,
  gradeThresholdChallenge,
  gradeTreeChallenge,
  gradientRegime,
  makeImbalanceFixture,
  makeShiftFixture,
  passingThresholdRange,
  readChallengeProgress,
  recordChallengePass,
} from "../src/lib/learn/challenges.mjs";

test("imbalance fixture is seeded and imbalanced; a passing threshold band exists", () => {
  const fixture = makeImbalanceFixture();
  assert.deepEqual(fixture, makeImbalanceFixture());
  const positives = fixture.filter((r) => r.label === 1).length;
  assert.ok(positives >= 25 && positives <= 60, `positives ${positives} of 400`);
  const range = passingThresholdRange();
  assert.ok(range, "a passing threshold band must exist");
  assert.ok(range.min >= 0.4 && range.max <= 0.6, `range ${range.min}-${range.max}`);
  const passing = gradeThresholdChallenge(range.min);
  assert.equal(passing.pass, true);
  assert.ok(passing.recall >= 0.75 && passing.precision >= 0.3);
  const lazy = gradeThresholdChallenge(0.05);
  assert.equal(lazy.pass, false, "flag-everything fails precision");
  const strict = gradeThresholdChallenge(0.9);
  assert.equal(strict.pass, false, "miss-everything fails recall");
  assert.throws(() => gradeThresholdChallenge(2), /between 0 and 1/);
});

test("retrieval challenge: passing configs exist and weak configs fail honestly", () => {
  const passing = evaluateRetrievalChallenge({ topK: 4, budget: 1200, compress: true });
  assert.equal(passing.pass, true);
  assert.ok(passing.recallAtK >= 0.66);
  assert.ok(passing.relevantInContext >= 2);
  assert.ok(passing.usedTokens <= 1200);
  const weak = evaluateRetrievalChallenge({ topK: 2, budget: 600, compress: true });
  assert.equal(weak.pass, false);
  const uncompressed = evaluateRetrievalChallenge({ topK: 4, budget: 600, compress: false });
  assert.equal(uncompressed.pass, false, "raw chunks at 600 tokens cannot fit 2 relevant docs");
  assert.throws(() => evaluateRetrievalChallenge({ topK: 99 }), /Top-k/);
  assert.throws(() => evaluateRetrievalChallenge({ budget: 10 }), /Budget/);
});

test("gradient challenge grades regime and clipping by recomputation", () => {
  assert.equal(gradientRegime(30, 0.8), "vanishing");
  assert.equal(gradientRegime(10, 1.0), "stable");
  assert.equal(gradientRegime(20, 1.3), "exploding");
  const pass = gradeGradientChallenge({ depth: 20, gain: 1.3, regime: "exploding", clip: 1 });
  assert.equal(pass.pass, true);
  assert.ok(pass.factor > 100);
  const wrongRegime = gradeGradientChallenge({ depth: 20, gain: 1.3, regime: "stable", clip: 1 });
  assert.equal(wrongRegime.pass, false);
  const unclipped = gradeGradientChallenge({ depth: 20, gain: 1.3, regime: "exploding", clip: null });
  assert.equal(unclipped.pass, false);
  const vanishingPass = gradeGradientChallenge({ depth: 30, gain: 0.8, regime: "vanishing", clip: null });
  assert.equal(vanishingPass.pass, true);
  assert.throws(() => gradeGradientChallenge({ depth: 0, gain: 1, regime: "stable", clip: null }), /Depth/);
  assert.throws(() => gradeGradientChallenge({ depth: 5, gain: 1, regime: "weird", clip: null }), /Regime/);
});

test("challenge completion records only passes and survives storage round-trips", () => {
  const store = new Map();
  const storage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, v),
    removeItem: (k) => store.delete(k),
  };
  assert.deepEqual(readChallengeProgress(storage).completed, {});
  const afterFail = recordChallengePass(storage, "gradient-regime", false);
  assert.deepEqual(afterFail.completed, {}, "fails are not recorded");
  const afterPass = recordChallengePass(storage, "gradient-regime", true);
  assert.equal(afterPass.completed["gradient-regime"], true);
  assert.deepEqual(readChallengeProgress(storage).completed, { "gradient-regime": true });
  assert.throws(() => recordChallengePass(storage, "nope", true), /Unknown challenge/);
  assert.deepEqual(CHALLENGE_IDS, ["imbalanced-threshold", "retrieval-budget", "gradient-regime", "distribution-shift", "fix-overfit-tree", "inference-optimization"]);
});

test("distribution-shift challenge recomputes PSI and grades diagnosis + alarm", () => {
  const covariate = computeShiftStats(makeShiftFixture("covariate"));
  assert.ok(covariate.psi > 1, `covariate PSI ${covariate.psi}`);
  assert.equal(covariate.diagnosis, "covariate shift");
  const none = computeShiftStats(makeShiftFixture("none"));
  assert.ok(none.psi < 0.1, `stable PSI ${none.psi}`);
  assert.equal(none.diagnosis, "no shift");

  const pass = gradeShiftChallenge({ diagnosis: "covariate shift", threshold: 0.1 });
  assert.equal(pass.pass, true);
  assert.equal(pass.alarmFires, true);
  assert.equal(gradeShiftChallenge({ diagnosis: "no shift", threshold: 0.1 }).pass, false);
  const silentAlarm = gradeShiftChallenge({ diagnosis: "no shift", threshold: 0.25 }, makeShiftFixture("none"));
  assert.equal(silentAlarm.pass, false, "correct diagnosis with a deaf alarm still fails");
  assert.match(silentAlarm.message, /alarm never fires/u);
  assert.equal(gradeShiftChallenge({ diagnosis: "no shift", threshold: 0.01 }, makeShiftFixture("none")).pass, true);
  assert.throws(() => gradeShiftChallenge({ diagnosis: "weird", threshold: 0.1 }), /Diagnosis/);
  assert.throws(() => gradeShiftChallenge({ diagnosis: "no shift", threshold: 5 }), /threshold/);
});

test("fix-overfit-tree challenge fits a real CART and grades by held-out evidence", () => {
  const pass = gradeTreeChallenge({ maxDepth: 3, minSamplesLeaf: 5 });
  assert.equal(pass.pass, true, JSON.stringify(pass));
  assert.ok(pass.validationAccuracy >= 0.8 && pass.gap <= 0.15);
  const shallow = gradeTreeChallenge({ maxDepth: 1, minSamplesLeaf: 5 });
  assert.equal(shallow.pass, false);
  assert.ok(shallow.validationAccuracy < 0.8, `depth-1 validation ${shallow.validationAccuracy}`);
  const memorized = gradeTreeChallenge({ maxDepth: 12, minSamplesLeaf: 1 });
  assert.equal(memorized.pass, false);
  assert.ok(memorized.gap > 0.15, `pure-leaf gap ${memorized.gap}`);
  assert.ok(memorized.trainAccuracy > 0.95, "deep pure tree memorizes training labels");
  assert.throws(() => gradeTreeChallenge({ maxDepth: 0, minSamplesLeaf: 5 }), /Max depth/);
  assert.throws(() => gradeTreeChallenge({ maxDepth: 3, minSamplesLeaf: 2 }), /Min samples per leaf/);
});

test("inference-optimization challenge grades the analytic cost model honestly", () => {
  const pass = gradeInferenceChallenge({ dtype: "fp16", kvCache: true, genTokens: 128 });
  assert.equal(pass.pass, true);
  assert.ok(pass.latencyMs <= 1200 && pass.quality >= 0.95);
  const slow = gradeInferenceChallenge({ dtype: "fp32", kvCache: true, genTokens: 128 });
  assert.equal(slow.pass, false);
  assert.ok(slow.latencyMs > 1200 && slow.quality >= 0.95, "fp32 fails on latency, not quality");
  const cheap = gradeInferenceChallenge({ dtype: "int8", kvCache: true, genTokens: 128 });
  assert.equal(cheap.pass, false);
  assert.ok(cheap.quality < 0.95 && cheap.latencyMs <= 1200, "int8 fails on quality, not latency");
  const long = gradeInferenceChallenge({ dtype: "fp16", kvCache: true, genTokens: 512 });
  assert.equal(long.pass, false);
  assert.ok(long.latencyMs > 1200, "long generations blow the budget even optimized");
  assert.throws(() => gradeInferenceChallenge({ dtype: "fp4", kvCache: true, genTokens: 128 }), /Dtype/);
  assert.throws(() => gradeInferenceChallenge({ dtype: "fp16", kvCache: true, genTokens: 8 }), /Generated tokens/);
});

test("learn page mounts graded challenges beyond the sigmoid lesson", () => {
  const page = fs.readFileSync(new URL("../src/app/learn/page.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/learn/ChallengesSection.tsx", import.meta.url), "utf8");
  assert.match(page, /ChallengesSection/u);
  assert.match(section, /gradeThresholdChallenge/u);
  assert.match(section, /evaluateRetrievalChallenge/u);
  assert.match(section, /gradeGradientChallenge/u);
  assert.match(section, /gradeShiftChallenge/u);
  assert.match(section, /gradeTreeChallenge/u);
  assert.match(section, /gradeInferenceChallenge/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
