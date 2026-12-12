import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import {
  bestRank1Approximation,
  frobeniusNorm,
  matmul,
  mergeLoraUpdate,
  parameterCounts,
  plantedDelta,
  subtract,
} from "../../src/lib/research/lora-math.ts";

test("planted rank-2 target factors exactly, and rank-1 cannot represent it", () => {
  const { target, factorsB, factorsA } = plantedDelta();
  assert.deepEqual(matmul(factorsB, factorsA), target);
  const rank1 = bestRank1Approximation(target);
  assert.ok(rank1, "non-zero target has a rank-1 approximation");
  const error = frobeniusNorm(subtract(target, rank1.approximation));
  assert.ok(error > 0.5, `rank-1 Frobenius error ${error} should be clearly positive`);
  assert.ok(error < frobeniusNorm(target), "rank-1 beats the zero approximation");
  assert.ok(rank1.singularValue > 0);
});

test("zero matrix has no rank-1 component; shapes and bounds are validated", () => {
  assert.equal(bestRank1Approximation([[0, 0], [0, 0]]), null);
  assert.throws(() => matmul([[1, 2]], [[1], [2], [3]]), /Inner dimensions/);
  assert.throws(() => matmul([[1, Number.NaN]], [[1], [2]]), /finite/);
  assert.throws(() => parameterCounts(0, 1), /Dimension/);
  assert.throws(() => parameterCounts(64, 128), /Rank/);
  assert.throws(() => mergeLoraUpdate([[1]], [[1, 2]], [[1], [1]], -1, 1), /Alpha|shape|Inner/);
});

test("parameter accounting matches 2dr vs d² and merging applies alpha/r exactly", () => {
  assert.deepEqual(parameterCounts(768, 8), { full: 589824, lora: 12288, ratioPercent: (12288 / 589824) * 100 });
  const counts = parameterCounts(4096, 16);
  assert.ok(counts.ratioPercent < 1, `ratio ${counts.ratioPercent}% should stay tiny`);
  const { target, factorsB, factorsA } = plantedDelta();
  const identity = target.map((row, i) => row.map((_, j) => (i === j ? 1 : 0)));
  const merged = mergeLoraUpdate(identity, factorsB, factorsA, 4, 2); // scale = 2
  const doubled = matmul(factorsB, factorsA).map((row, i) => row.map((v, j) => (i === j ? 1 : 0) + 2 * v));
  assert.deepEqual(merged, doubled);
  const unmerged = mergeLoraUpdate(identity, factorsB, factorsA, 0, 2);
  assert.deepEqual(unmerged, identity, "alpha = 0 leaves the base weight untouched");
});

test("lora paper page computes from the shared module, cites the primary source, and states its limits", () => {
  const component = fs.readFileSync(new URL("../../src/app/research/lora/LoRAPaper.tsx", import.meta.url), "utf8");
  const page = fs.readFileSync(new URL("../../src/app/research/lora/page.tsx", import.meta.url), "utf8");
  assert.match(component, /parameterCounts\(dimension/u);
  assert.match(component, /plantedDelta\(\)/u);
  assert.match(component, /bestRank1Approximation/u);
  assert.match(component, /mergeLoraUpdate/u);
  assert.match(component, /https:\/\/arxiv\.org\/abs\/2106\.09685/u);
  assert.match(component, /2·d·r/u);
  assert.match(component, /No pretrained model is adapted here|No training and no benchmark/u);
  assert.match(component, /\/labs\/transformer/u);
  assert.match(page, /LoRAPaper/u);
  assert.doesNotMatch(component, /fine-tuned (the|our) model|GPT-3 (fine-tuned|results)|perplexity improved/u);
});
