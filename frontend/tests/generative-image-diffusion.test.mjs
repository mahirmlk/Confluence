import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { buildSchedule } from "../src/app/labs/generative/diffusion-core.mjs";
import {
  evaluateGenerated,
  generateImages,
  makeImageDataset,
  posteriorMeanImage,
  posteriorWeights,
} from "../src/app/labs/generative/image-diffusion-core.mjs";

test("dataset is seeded, balanced, and posterior weights are a distribution", () => {
  const dataset = makeImageDataset(96, 42);
  assert.deepEqual(dataset, makeImageDataset(96, 42));
  assert.equal(dataset.length, 96);
  assert.deepEqual([0, 1, 2].map((c) => dataset.filter((d) => d.label === c).length), [32, 32, 32]);
  const schedule = buildSchedule(64);
  const clean = dataset[0].pixels;
  const weights = posteriorWeights(clean, 32, schedule, dataset);
  assert.ok(Math.abs(weights.reduce((s, v) => s + v, 0) - 1) < 1e-9);
  // A noiseless image read as x_32 is legitimately diffuse (it is less noisy
  // than any true x_32); the source item should still be the argmax.
  assert.equal(weights.indexOf(Math.max(...weights)), 0);
  assert.ok(weights[0] > 0.2, `source item should lead the posterior, got ${weights[0]}`);
  const meanImage = posteriorMeanImage(clean, 32, schedule, dataset);
  assert.equal(meanImage.length, 256);
  assert.ok(meanImage.every(Number.isFinite));
  assert.throws(() => makeImageDataset(10), /24 to 512/);
  assert.throws(() => posteriorWeights([1, 2], 32, schedule, dataset), /256 finite/);
});

test("ancestral generation memorizes by construction (exact final posterior)", () => {
  const { generated, dataset } = generateImages({ method: "ancestral", nfe: 16, samples: 24, seed: 1000 });
  const evaluation = evaluateGenerated(generated, dataset);
  assert.equal(evaluation.memorizedFraction, 1, "ancestral t=0 returns the sampled dataset item verbatim");
  assert.ok(evaluation.meanNearestDistance < 1e-9);
  for (const gen of generated) {
    assert.deepEqual(gen.pixels, dataset[gen.datasetIndex].pixels);
  }
});

test("DDIM generation is deterministic, non-memorizing, and sharpens with NFE", () => {
  const low = generateImages({ method: "ddim", nfe: 4, samples: 24, seed: 1000 });
  const high = generateImages({ method: "ddim", nfe: 64, samples: 24, seed: 1000 });
  const lowEval = evaluateGenerated(low.generated, low.dataset);
  const highEval = evaluateGenerated(high.generated, high.dataset);
  assert.equal(lowEval.memorizedFraction, 0);
  assert.equal(highEval.memorizedFraction, 0);
  assert.ok(highEval.meanNearestDistance < lowEval.meanNearestDistance,
    `NN distance should fall with NFE: ${lowEval.meanNearestDistance} -> ${highEval.meanNearestDistance}`);
  assert.ok(Math.abs(highEval.templateClassShares.reduce((s, v) => s + v, 0) - 1) < 1e-9);
  const again = generateImages({ method: "ddim", nfe: 4, samples: 24, seed: 1000 });
  assert.deepEqual(again.generated.map((g) => g.pixels[0]), low.generated.map((g) => g.pixels[0]));
  assert.throws(() => generateImages({ method: "euler" }), /Method/);
  assert.throws(() => generateImages({ samples: 0 }), /Samples/);
});

test("generative lab mounts the image diffusion section with finite-data framing", () => {
  const lab = fs.readFileSync(new URL("../src/app/labs/generative/GenerativeDiffusionLab.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/labs/generative/ImageDiffusionSection.tsx", import.meta.url), "utf8");
  assert.match(lab, /<ImageDiffusionSection \/>/u);
  assert.match(section, /generateImages/u);
  assert.match(section, /memorizes by construction|memorization by construction/iu);
  assert.doesNotMatch(section, /fetch\(/u);
});
