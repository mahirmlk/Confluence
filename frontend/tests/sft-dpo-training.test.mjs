import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { getTinyTransformerMlpInputWeights } from "@confluence/transformer-core/tiny-transformer";
import {
  DPO_TRIPLE,
  SFT_HELD_OUT,
  dpoLoss,
  finiteDifferenceGradient,
  impliedWinProbability,
  sftLoss,
  tokenLogProbability,
  trainDpoOnFixture,
  trainSftOnFixture,
} from "@confluence/transformer-core/sft-dpo-training";

test("finite-difference gradient matches the analytic gradient of a quadratic", () => {
  const weights = [[1, -2], [0.5, 3]];
  // loss(w) = sum w^2 / 2 over a padded 4x4 by embedding the 2x2 in situ via custom fn on 4x4:
  const w4 = [[1, -2, 0, 0], [0.5, 3, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]];
  const gradient = finiteDifferenceGradient((w) => w.flat().reduce((s, v) => s + v * v / 2, 0), w4);
  for (let i = 0; i < 2; i += 1) {
    for (let j = 0; j < 2; j += 1) {
      assert.ok(Math.abs(gradient[i][j] - w4[i][j]) < 1e-4, `grad[${i}][${j}] ${gradient[i][j]} vs ${w4[i][j]}`);
    }
  }
  assert.throws(() => finiteDifferenceGradient(() => 0, [[1]]), /4×4/);
});

test("fixture losses are exact: DPO at init is ln2 with win probability 0.5", () => {
  const base = getTinyTransformerMlpInputWeights();
  assert.ok(Math.abs(dpoLoss(base, base) - Math.LN2) < 1e-9);
  assert.ok(Math.abs(impliedWinProbability(base, base) - 0.5) < 1e-9);
  const lp = tokenLogProbability(base, "the cat", "sat");
  assert.ok(Number.isFinite(lp) && lp <= 0);
  assert.ok(sftLoss(base) > 1.5, `initial SFT loss ${sftLoss(base)}`);
});

test("bounded SFT reduces train loss measurably and reports held-out honestly", async () => {
  const result = await trainSftOnFixture({ steps: 120, learningRate: 5, momentum: 0.9 });
  assert.ok(result.finalLoss < result.initialLoss - 0.05, `${result.initialLoss} -> ${result.finalLoss}`);
  assert.ok(Number.isFinite(result.heldOutLogProbabilityAfter));
  assert.equal(result.history[0].step, 0);
  assert.equal(result.history.at(-1).step, 120);
  // Only W1 changed shape: still 4x4 finite.
  assert.equal(result.weights.length, 4);
  assert.ok(result.weights.every((row) => row.length === 4 && row.every(Number.isFinite)));
});

test("bounded DPO increases implied win probability from the 0.5 start", async () => {
  const result = await trainDpoOnFixture({ steps: 120, learningRate: 5, momentum: 0.9, beta: 0.5 });
  assert.ok(Math.abs(result.winProbabilityBefore - 0.5) < 1e-9);
  assert.ok(result.winProbabilityAfter > 0.52, `winp ${result.winProbabilityAfter}`);
  assert.ok(result.finalLoss < result.initialLoss);
  assert.ok(result.chosenLogProbabilityAfter > result.chosenLogProbabilityBefore);
});

test("invalid training controls reject", async () => {
  await assert.rejects(trainSftOnFixture({ steps: 0 }), /Steps/);
  await assert.rejects(trainSftOnFixture({ learningRate: 0 }), /Learning rate/);
  await assert.rejects(trainDpoOnFixture({ beta: 0 }), /β/);
  assert.throws(() => tokenLogProbability([[1]], "the cat", "sat"), /4×4/);
  assert.throws(() => tokenLogProbability(getTinyTransformerMlpInputWeights(), "the cat", "zebra"), /vocabulary/);
});

test("section wires both runs with honest subset copy", () => {
  const section = fs.readFileSync(new URL("../src/app/labs/transformer/SftDpoSection.tsx", import.meta.url), "utf8");
  const lab = fs.readFileSync(new URL("../src/app/labs/transformer/TransformerMicroscope.tsx", import.meta.url), "utf8");
  assert.match(lab, /SftDpoSection/u);
  assert.match(section, /trainSftOnFixture/u);
  assert.match(section, /trainDpoOnFixture/u);
  assert.match(section, /Only the 16 entries/u);
  assert.match(section, /ln 2|0\.693/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
