import test from "node:test";
import assert from "node:assert/strict";
import { compareProbabilities, computeLoraUpdate, createDefaultLoraFactors } from "../../src/lib/transformer/lora-adapter.ts";
import {
  getTinyTransformerMlpInputWeights,
  runTinyTransformer,
  runTinyTransformerWithMlpInputWeights,
} from "../../src/lib/transformer/tiny-transformer.ts";

const sum = (values) => values.reduce((total, value) => total + value, 0);

test("LoRA computes the scaled matrix product and correct trainable parameter count", () => {
  const base = Array.from({ length: 4 }, (_, row) => Array.from({ length: 4 }, (_, column) => row * 4 + column));
  const factors = { A: [[1], [2], [3], [4]], B: [[3, 2, 1, 0]], alpha: 2 };
  const update = computeLoraUpdate(base, factors);
  assert.equal(update.rank, 1);
  assert.equal(update.scaling, 2);
  assert.deepEqual(update.deltaWeights[0], [6, 4, 2, 0]);
  assert.deepEqual(update.deltaWeights[3], [24, 16, 8, 0]);
  assert.deepEqual(update.effectiveWeights[0], [6, 5, 4, 3]);
  assert.equal(update.baseParameterCount, 16);
  assert.equal(update.trainableParameterCount, 8);
  assert.equal(update.trainableFraction, 0.5);
  assert.deepEqual(base[0], [0, 1, 2, 3], "base matrix is frozen and not mutated");
});

test("rank and alpha scaling are explicit, with zero alpha reproducing the base matrix", () => {
  const base = getTinyTransformerMlpInputWeights();
  const rankOne = computeLoraUpdate(base, { ...createDefaultLoraFactors(1), alpha: 0 });
  const rankThree = computeLoraUpdate(base, createDefaultLoraFactors(3));
  assert.deepEqual(rankOne.effectiveWeights, base);
  assert.equal(rankOne.trainableParameterCount, 8);
  assert.equal(rankThree.trainableParameterCount, 24);
  assert.equal(rankThree.scaling, 1);
});

test("adapter changes the same transformer forward pass and keeps output probabilities normalized", () => {
  const prompt = "the cat sat";
  const baseline = runTinyTransformer(prompt);
  const adapter = computeLoraUpdate(getTinyTransformerMlpInputWeights(), createDefaultLoraFactors(1));
  const changed = runTinyTransformerWithMlpInputWeights(prompt, adapter.effectiveWeights);
  assert.deepEqual(changed.mlpInputWeights, adapter.effectiveWeights);
  assert.ok(changed.mlpPreActivation.some((row, rowIndex) => row.some((value, column) => Math.abs(value - baseline.mlpPreActivation[rowIndex][column]) > 1e-12)));
  assert.ok(changed.probabilities.some((value, index) => Math.abs(value - baseline.probabilities[index]) > 1e-12));
  assert.ok(Math.abs(sum(changed.probabilities) - 1) < 1e-12);
});

test("zero scale preserves the measured next-token probabilities and challenge comparison is tolerant", () => {
  const prompt = "the cat sat";
  const baseline = runTinyTransformer(prompt);
  const factors = createDefaultLoraFactors(3);
  factors.alpha = 0;
  const adapter = computeLoraUpdate(getTinyTransformerMlpInputWeights(), factors);
  const changed = runTinyTransformerWithMlpInputWeights(prompt, adapter.effectiveWeights);
  assert.deepEqual(changed.probabilities, baseline.probabilities);
  assert.deepEqual(compareProbabilities(baseline.probabilities, changed.probabilities), {
    same: true,
    maxAbsDifference: 0,
    tolerance: 1e-12,
  });
  assert.deepEqual(compareProbabilities([0.25, 0.75], [0.25 + 1e-13, 0.75 - 1e-13]).same, true);
  assert.throws(() => compareProbabilities([0.5], [0.5, 0.5]), /equally sized/);
});

test("matrix, factor, and rank limits reject malformed or non-finite values", () => {
  const base = getTinyTransformerMlpInputWeights();
  assert.throws(() => createDefaultLoraFactors(0), /Rank must be an integer/);
  assert.throws(() => createDefaultLoraFactors(5), /Rank must be an integer/);
  assert.throws(() => computeLoraUpdate(base, { ...createDefaultLoraFactors(1), alpha: 33 }), /alpha must be between/);
  assert.throws(() => computeLoraUpdate(base, { A: [[1]], B: [[1]], alpha: 1 }), /A must be 4×rank/);
  const oversized = createDefaultLoraFactors(1);
  oversized.B[0][0] = Number.POSITIVE_INFINITY;
  assert.throws(() => computeLoraUpdate(base, oversized), /factors must be finite/);
  assert.throws(() => runTinyTransformerWithMlpInputWeights("the cat", [[1]]), /finite 4×4 matrix/);
});
