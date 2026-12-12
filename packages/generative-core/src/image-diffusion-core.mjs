import { buildSchedule, createRandom } from "./diffusion-core.mjs";
import { makeTinyShapeImage } from "../../vision-core/src/vit-core.mjs";

/**
 * Image diffusion on a finite dataset of 16×16 shape images, with exact
 * finite-dataset posteriors. The "data distribution" is the empirical
 * distribution over N clean images; forward noising is per-pixel Gaussian
 * (same schedule family as the 1-D lab). Reverse steps use the exact
 * posterior over dataset items given x_t:
 *
 *   ancestral: sample item k ∝ w_k(x_t), then sample x_{t-1} from the
 *              closed-form q(x_{t-1} | x_t, x_0k). At t=1 this returns
 *              x_0k verbatim — finite-dataset ancestral sampling
 *              memorizes by construction (measured and stated below).
 *   DDIM:      x̂₀ = posterior-mean image Σ w_k·x0k, deterministic
 *              η=0-style update along a timestep subsequence.
 *
 * This is a 16×16 toy distribution, not image generation at scale and
 * not a learned denoiser: posteriors are exact because the dataset is
 * finite and known. Metrics: nearest-dataset distance (memorization)
 * and template class purity of generated samples.
 */

const SIZE = 16;
const PIXELS = SIZE * SIZE;

function gaussian(random) {
  const u = Math.max(random(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

export function makeImageDataset(count = 96, seed = 42) {
  if (!Number.isInteger(count) || count < 24 || count > 512) {
    throw new RangeError("Image dataset count must be an integer from 24 to 512.");
  }
  return Array.from({ length: count }, (_, i) => {
    const label = i % 3;
    return { id: i, label, pixels: makeTinyShapeImage(label, seed + i * 31 + label * 7919) };
  });
}

/** Posterior weights over dataset items given a noisy image at time t. */
export function posteriorWeights(xt, t, schedule, dataset) {
  if (!Array.isArray(xt) || xt.length !== PIXELS || !xt.every(Number.isFinite)) {
    throw new RangeError(`Noisy image needs ${PIXELS} finite pixels.`);
  }
  if (!Number.isInteger(t) || t < 1 || t > schedule.steps) throw new RangeError("Timestep out of range.");
  const alphaBar = schedule.alphaBar[t];
  const variance = Math.max(1e-12, 1 - alphaBar);
  const root = Math.sqrt(alphaBar);
  const logWeights = dataset.map((item) => {
    let dist = 0;
    for (let k = 0; k < PIXELS; k += 1) {
      const d = xt[k] - root * item.pixels[k];
      dist += d * d;
    }
    return -dist / (2 * variance);
  });
  const max = Math.max(...logWeights);
  const weights = logWeights.map((v) => Math.exp(v - max));
  const total = weights.reduce((s, v) => s + v, 0);
  return weights.map((v) => v / total);
}

function sampleIndex(weights, random) {
  const draw = random();
  let cumulative = 0;
  for (let i = 0; i < weights.length; i += 1) {
    cumulative += weights[i];
    if (draw <= cumulative) return i;
  }
  return weights.length - 1;
}

/** One ancestral reverse step t -> s (s < t) via exact component posterior. */
export function ancestralStep(xt, t, s, schedule, dataset, random) {
  const weights = posteriorWeights(xt, t, schedule, dataset);
  const item = dataset[sampleIndex(weights, random)];
  if (s === 0) return { pixels: [...item.pixels], datasetIndex: dataset.indexOf(item) };
  const alphaBarT = schedule.alphaBar[t];
  const alphaBarS = schedule.alphaBar[s];
  const betaT = schedule.beta[t];
  const coefX0 = (Math.sqrt(alphaBarS) * betaT) / (1 - alphaBarT);
  const coefXt = (Math.sqrt(schedule.alpha[t]) * (1 - alphaBarS)) / (1 - alphaBarT);
  const variance = (betaT * (1 - alphaBarS)) / (1 - alphaBarT);
  const sd = Math.sqrt(Math.max(0, variance));
  const pixels = xt.map((value, k) => coefX0 * item.pixels[k] + coefXt * value + sd * gaussian(random));
  return { pixels, datasetIndex: dataset.indexOf(item) };
}

/** Posterior-mean clean image x̂0 = Σ w_k x0k at time t. */
export function posteriorMeanImage(xt, t, schedule, dataset) {
  const weights = posteriorWeights(xt, t, schedule, dataset);
  const out = new Array(PIXELS).fill(0);
  weights.forEach((w, i) => {
    if (w === 0) return;
    const px = dataset[i].pixels;
    for (let k = 0; k < PIXELS; k += 1) out[k] += w * px[k];
  });
  return out;
}

/** One DDIM step t -> s using the posterior-mean x̂0 (eta=0). */
export function ddimStep(xt, t, s, schedule, dataset) {
  const x0 = posteriorMeanImage(xt, t, schedule, dataset);
  if (s === 0) return { pixels: x0, datasetIndex: -1 };
  const abT = schedule.alphaBar[t];
  const abS = schedule.alphaBar[s];
  const pixels = xt.map((value, k) => {
    const epsilon = (value - Math.sqrt(abT) * x0[k]) / Math.sqrt(Math.max(1e-12, 1 - abT));
    return Math.sqrt(abS) * x0[k] + Math.sqrt(Math.max(0, 1 - abS)) * epsilon;
  });
  return { pixels, datasetIndex: -1 };
}

function subsequence(nfe, totalSteps) {
  const targets = [];
  for (let k = nfe - 1; k >= 1; k -= 1) targets.push(Math.round((k * totalSteps) / nfe));
  targets.push(0);
  return [...new Set(targets)];
}

/**
 * Generate images from pure noise at time T (terminal alphaBar ≈ 0.001
 * for the lab schedule, so the start is effectively standard normal —
 * stated in the UI). Deterministic per seed + sample index.
 */
export function generateImages({ method = "ancestral", nfe = 16, samples = 12, seed = 1000, datasetSize = 96 } = {}) {
  if (method !== "ancestral" && method !== "ddim") throw new RangeError('Method must be "ancestral" or "ddim".');
  if (!Number.isInteger(samples) || samples < 1 || samples > 128) throw new RangeError("Samples must be an integer from 1 to 128.");
  const schedule = buildSchedule(64);
  const dataset = makeImageDataset(datasetSize, 42);
  const targets = subsequence(nfe, schedule.steps);
  const generated = [];
  for (let i = 0; i < samples; i += 1) {
    const random = createRandom(seed + i);
    let pixels = Array.from({ length: PIXELS }, () => gaussian(random));
    let current = schedule.steps;
    let datasetIndex = -1;
    for (const target of targets) {
      const step = method === "ancestral"
        ? ancestralStep(pixels, current, target, schedule, dataset, random)
        : ddimStep(pixels, current, target, schedule, dataset);
      pixels = step.pixels;
      datasetIndex = step.datasetIndex;
      current = target;
      if (target === 0) break;
    }
    generated.push({ pixels, datasetIndex, memorized: datasetIndex >= 0 });
  }
  return { generated, dataset, scheduleSteps: schedule.steps, method, nfe };
}

/** Nearest-dataset MSE distance, template-class shares, and memorization for generated images. */
export function evaluateGenerated(generated, dataset) {
  const classMeans = [0, 1, 2].map((label) => {
    const items = dataset.filter((d) => d.label === label);
    const mean = new Array(PIXELS).fill(0);
    for (const item of items) item.pixels.forEach((v, k) => { mean[k] += v / items.length; });
    return mean;
  });
  const templateCounts = [0, 0, 0];
  let distanceSum = 0;
  for (const gen of generated) {
    let best = Infinity;
    let bestLabel = 0;
    classMeans.forEach((mean, label) => {
      let dist = 0;
      for (let k = 0; k < PIXELS; k += 1) dist += (gen.pixels[k] - mean[k]) ** 2;
      if (dist < best) { best = dist; bestLabel = label; }
    });
    templateCounts[bestLabel] += 1;
    let nn = Infinity;
    for (const item of dataset) {
      let dist = 0;
      for (let k = 0; k < PIXELS; k += 1) {
        const d = gen.pixels[k] - item.pixels[k];
        dist += d * d;
      }
      if (dist < nn) nn = dist;
    }
    distanceSum += nn / PIXELS;
  }
  const memorized = generated.filter((g) => g.memorized).length;
  return {
    count: generated.length,
    meanNearestDistance: distanceSum / Math.max(1, generated.length),
    memorizedFraction: generated.length ? memorized / generated.length : 0,
    templateClassShares: templateCounts.map((c) => (generated.length ? c / generated.length : 0)),
  };
}
