import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  CHALLENGE_IDS,
  evaluateRetrievalChallenge,
  gradeGradientChallenge,
  gradeThresholdChallenge,
  gradientRegime,
  makeImbalanceFixture,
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
  assert.deepEqual(CHALLENGE_IDS, ["imbalanced-threshold", "retrieval-budget", "gradient-regime"]);
});

test("learn page mounts graded challenges beyond the sigmoid lesson", () => {
  const page = fs.readFileSync(new URL("../src/app/learn/page.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/learn/ChallengesSection.tsx", import.meta.url), "utf8");
  assert.match(page, /ChallengesSection/u);
  assert.match(section, /gradeThresholdChallenge/u);
  assert.match(section, /evaluateRetrievalChallenge/u);
  assert.match(section, /gradeGradientChallenge/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
