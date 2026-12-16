import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  PRETRAINED_DENOISER_SHA256,
  PRETRAINED_DIFFUSION_CARD,
  createSeededRandom,
  denoiserNoisyBatchLoss,
  denoiseEpsilon,
  loadPretrainedDenoiser,
  samplePretrainedDiffusion,
} from "@confluence/generative-core/pretrained-diffusion";

const here = path.dirname(fileURLToPath(import.meta.url));
const artifactPath = path.resolve(here, "../../../packages/generative-core/assets/pretrained-denoiser.json");
const artifactText = fs.readFileSync(artifactPath, "utf8");
const artifact = JSON.parse(artifactText);

function makeShapeSamples(count, seed) {
  let state = seed >>> 0;
  const random = () => { state = (state * 1664525 + 1013904223) >>> 0; return state / 4294967296; };
  const samples = [];
  for (let index = 0; index < count; index += 1) {
    const label = index % 3;
    const pixels = new Array(256).fill(0);
    const x0 = 2 + Math.floor(random() * 4);
    const y0 = 2 + Math.floor(random() * 4);
    const len = 6 + Math.floor(random() * 5);
    const th = 2 + Math.floor(random() * 2);
    const paint = (r, c) => { if (r >= 0 && r < 16 && c >= 0 && c < 16) pixels[r * 16 + c] = 1; };
    if (label === 0) {
      for (let r = y0; r < y0 + th; r += 1) for (let c = x0; c < x0 + len; c += 1) paint(r, c);
    } else if (label === 1) {
      for (let c = x0; c < x0 + th; c += 1) for (let r = y0; r < y0 + len; r += 1) paint(r, c);
    } else {
      for (let r = y0; r < y0 + th; r += 1) for (let c = x0; c < x0 + len; c += 1) paint(r, c);
      const mid = x0 + Math.floor(len / 2);
      for (let c = mid; c < mid + th; c += 1) for (let r = y0 - 2; r < y0 + len + 1; r += 1) paint(r, c);
    }
    const noisy = pixels.map((v) => Math.max(0, Math.min(1, v + (random() - 0.5) * 0.2)));
    const down = new Array(64).fill(0);
    for (let y = 0; y < 16; y += 1) {
      for (let x = 0; x < 16; x += 1) {
        down[Math.floor(y / 2) * 8 + Math.floor(x / 2)] += noisy[y * 16 + x] / 4;
      }
    }
    samples.push(down.map((v) => v * 2 - 1));
  }
  return samples;
}

test("pinned artifact checksum matches the recorded sha256", () => {
  const sha = createHash("sha256").update(artifactText).digest("hex");
  assert.equal(sha, PRETRAINED_DENOISER_SHA256);
  assert.equal(artifact.format, "confluence-pretrained-denoiser-v3");
  assert.equal(artifact.meta.trainingSeed, 20261213);
  assert.ok(artifact.meta.datasetSize >= 120, "training set must be the bounded fixture size or larger");
});

test("loadPretrainedDenoiser validates shapes and rejects malformed artifacts", () => {
  const model = loadPretrainedDenoiser(artifact);
  assert.equal(model.layers.fc1.kernelShape.join("x"), "80x256");
  assert.throws(() => loadPretrainedDenoiser({ format: "nope", layers: {} }), /Unsupported/u);
  assert.throws(() => loadPretrainedDenoiser(null), /must be an object/u);
  const broken = JSON.parse(artifactText);
  broken.layers.fc3.kernel = broken.layers.fc3.kernel.slice(0, 10);
  assert.throws(() => loadPretrainedDenoiser(broken), /kernel length/u);
});

test("denoiser beats the zero predictor on held-out noisy fixture samples", () => {
  const model = loadPretrainedDenoiser(artifact);
  const heldOut = makeShapeSamples(24, 777);
  const { loss, zeroBaseline } = denoiserNoisyBatchLoss(model, heldOut, 4242);
  assert.ok(loss < zeroBaseline * 0.75, `denoiser loss ${loss} not below 75% of zero baseline ${zeroBaseline}`);
  assert.ok(Number.isFinite(loss) && Number.isFinite(zeroBaseline));
});

test("denoiseEpsilon is finite, deterministic, and timestep-sensitive", () => {
  const model = loadPretrainedDenoiser(artifact);
  const random = createSeededRandom(5);
  const image = Array.from({ length: 64 }, () => random() * 2 - 1);
  const a = denoiseEpsilon(model, image, 10);
  const b = denoiseEpsilon(model, image, 10);
  const c = denoiseEpsilon(model, image, 60);
  assert.equal(a.length, 64);
  assert.ok([...a].every(Number.isFinite));
  assert.deepEqual([...a], [...b]);
  const diff = a.reduce((s, v, i) => s + Math.abs(v - c[i]), 0);
  assert.ok(diff > 0.01, "different timesteps must change the prediction");
  assert.throws(() => denoiseEpsilon(model, image, 100), /outside the schedule/u);
});

test("sampling is seeded-deterministic with honest NFE and sane output statistics", () => {
  const model = loadPretrainedDenoiser(artifact);
  const first = samplePretrainedDiffusion(model, { seed: 42 });
  const second = samplePretrainedDiffusion(model, { seed: 42 });
  const other = samplePretrainedDiffusion(model, { seed: 43 });
  assert.deepEqual(first.image, second.image);
  assert.notDeepEqual(first.image, other.image);
  assert.equal(first.nfe, PRETRAINED_DIFFUSION_CARD.timesteps);
  assert.equal(first.frames.length, 10); // t = 90, 80, ..., 0 (every 10 steps)
  assert.ok(first.image.every((v) => v >= -1 && v <= 1));
  const mean = first.image.reduce((s, v) => s + v, 0) / first.image.length;
  const variance = first.image.reduce((s, v) => s + (v - mean) ** 2, 0) / first.image.length;
  // Fixture images are mostly background (-1) with bright bars: means are
  // negative-leaning and variance clearly nonzero for a real sample.
  assert.ok(mean > -0.95 && mean < 0.2, `sample mean ${mean} outside fixture-plausible range`);
  assert.ok(variance > 0.02, `sample variance ${variance} too flat for a generated fixture image`);
});
