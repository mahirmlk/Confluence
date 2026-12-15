/**
 * Pretrained diffusion replay: authentic sampling with a learned
 * epsilon-prediction denoiser whose weights were pretrained offline
 * by `scripts/train-pretrained-denoiser.cjs` on this lab's seeded
 * synthetic shapes (16x16 bars/plus) and pinned in
 * `assets/pretrained-denoiser.json` (sha256 recorded below, verified
 * in tests). Inference is the exact forward pass of that MLP in
 * plain JS (matvec + ReLU), so replay needs no ML runtime in the
 * browser. This is a small model pretrained on synthetic fixture
 * data for teaching — NOT a foundation image model, and no external
 * weights are involved. Quality is bounded by the measured training
 * loss recorded in the artifact meta (see ledger/PR).
 */

export const PRETRAINED_DENOISER_SHA256 = "d7c20c354753bf0352c4cb3575d64731a1a9fc9386d6e079900befe3bf23deb9";

export const PRETRAINED_DIFFUSION_CARD = {
  name: "confluence-pretrained-denoiser-v3",
  provenance: "Pretrained by scripts/train-pretrained-denoiser.cjs on seeded synthetic shapes (drawn 16x16, 2x2-downsampled to native 8x8; seed 20261213, 800 samples)",
  license: "Project fixture weights (no external model or dataset)",
  timesteps: 100,
  betaStart: 0.0001,
  betaEnd: 0.02,
} as const;

/** Native model resolution; sampler outputs are nearest-upsampled x2 to 16x16 for display. */
export const PRETRAINED_IMAGE_SIZE = 8;
export const PRETRAINED_DISPLAY_SIZE = 16;
export const PRETRAINED_TIME_DIM = 16;
export const PRETRAINED_HIDDEN_DIM = 256;

export interface PretrainedLayerWeights {
  kernel: number[];
  kernelShape: number[];
  bias: number[];
}

export interface PretrainedDenoiserArtifact {
  format: string;
  meta: Record<string, unknown>;
  layers: Record<string, PretrainedLayerWeights>;
}

export interface PretrainedDenoiser {
  layers: Record<string, PretrainedLayerWeights>;
  meta: Record<string, unknown>;
}

const EXPECTED_KERNEL_SHAPES: Record<string, number[]> = {
  fc1: [80, 256],
  fc2: [256, 256],
  fc3: [256, 64],
};

export function loadPretrainedDenoiser(artifact: unknown): PretrainedDenoiser {
  if (!artifact || typeof artifact !== "object" || Array.isArray(artifact)) {
    throw new TypeError("Pretrained denoiser artifact must be an object.");
  }
  const record = artifact as { format?: unknown; layers?: unknown; meta?: unknown };
  if (record.format !== "confluence-pretrained-denoiser-v3") {
    throw new TypeError(`Unsupported pretrained denoiser format: ${String(record.format)}`);
  }
  if (!record.layers || typeof record.layers !== "object" || Array.isArray(record.layers)) {
    throw new TypeError("Pretrained denoiser artifact is missing its layers.");
  }
  const layers = record.layers as Record<string, PretrainedLayerWeights>;
  for (const [name, shape] of Object.entries(EXPECTED_KERNEL_SHAPES)) {
    const layer = layers[name];
    if (!layer || !Array.isArray(layer.kernel) || !Array.isArray(layer.kernelShape) || !Array.isArray(layer.bias)) {
      throw new TypeError(`Pretrained denoiser layer missing or malformed: ${name}`);
    }
    if (JSON.stringify(layer.kernelShape) !== JSON.stringify(shape)) {
      throw new TypeError(`Pretrained denoiser layer ${name} has shape ${JSON.stringify(layer.kernelShape)}, expected ${JSON.stringify(shape)}.`);
    }
    const expectedCount = shape.reduce((acc, v) => acc * v, 1);
    if (layer.kernel.length !== expectedCount) {
      throw new TypeError(`Pretrained denoiser layer ${name} kernel length ${layer.kernel.length} != ${expectedCount}.`);
    }
    if (layer.bias.length !== shape[shape.length - 1]) {
      throw new TypeError(`Pretrained denoiser layer ${name} bias length mismatch.`);
    }
    if (!layer.kernel.every(Number.isFinite) || !layer.bias.every(Number.isFinite)) {
      throw new TypeError(`Pretrained denoiser layer ${name} contains non-finite weights.`);
    }
  }
  return {
    layers,
    meta: (record.meta && typeof record.meta === "object" ? record.meta : {}) as Record<string, unknown>,
  };
}

function timestepEmbedding(t: number, dim: number): number[] {
  const out = new Array<number>(dim).fill(0);
  for (let i = 0; i < dim / 2; i += 1) {
    const freq = Math.exp((-Math.log(10000) * i) / (dim / 2));
    const angle = t * freq;
    out[2 * i] = Math.sin(angle);
    out[2 * i + 1] = Math.cos(angle);
  }
  return out;
}

function dense(
  input: ArrayLike<number>,
  layer: PretrainedLayerWeights,
  relu: boolean,
): Float32Array {
  const [inDim, outDim] = layer.kernelShape as [number, number];
  const out = new Float32Array(outDim);
  const kernel = layer.kernel;
  for (let o = 0; o < outDim; o += 1) {
    let sum = layer.bias[o] as number;
    for (let i = 0; i < inDim; i += 1) {
      sum += (input[i] as number) * (kernel[i * outDim + o] as number);
    }
    out[o] = relu ? Math.max(0, sum) : sum;
  }
  return out;
}

/** Epsilon prediction for a flat 16x16 image in [-1, 1] at timestep t. */
export function denoiseEpsilon(model: PretrainedDenoiser, image: readonly number[], t: number): Float32Array {
  const dim = PRETRAINED_IMAGE_SIZE * PRETRAINED_IMAGE_SIZE;
  if (image.length !== dim) {
    throw new TypeError(`Denoiser expects ${dim} pixels, got ${image.length}.`);
  }
  if (!Number.isInteger(t) || t < 0 || t >= PRETRAINED_DIFFUSION_CARD.timesteps) {
    throw new RangeError(`Timestep ${t} is outside the schedule.`);
  }
  const emb = timestepEmbedding(t, PRETRAINED_TIME_DIM);
  const input = new Float32Array(dim + PRETRAINED_TIME_DIM);
  input.set(image, 0);
  input.set(emb, dim);
  const h1 = dense(input, model.layers.fc1 as PretrainedLayerWeights, true);
  const h2 = dense(h1, model.layers.fc2 as PretrainedLayerWeights, true);
  return dense(h2, model.layers.fc3 as PretrainedLayerWeights, false);
}

export function diffusionSchedule(): { betas: number[]; alphaBars: number[] } {
  const { timesteps, betaStart, betaEnd } = PRETRAINED_DIFFUSION_CARD;
  const betas: number[] = [];
  const alphaBars: number[] = [];
  let alphaBar = 1;
  for (let t = 0; t < timesteps; t += 1) {
    const beta = betaStart + ((betaEnd - betaStart) * t) / Math.max(1, timesteps - 1);
    betas.push(beta);
    alphaBar *= 1 - beta;
    alphaBars.push(alphaBar);
  }
  return { betas, alphaBars };
}

export function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function gaussian(random: () => number): number {
  let u = 0;
  do { u = random(); } while (u === 0);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

export interface PretrainedSampleResult {
  /** Final image clamped to [-1, 1], nearest-upsampled x2 from the native 8x8 model output to 16x16 for display. */
  image: number[];
  /** Intermediate frames (every 10 steps plus final), clamped display values at 16x16. */
  frames: Array<{ timestep: number; image: number[] }>;
  /** Denoiser evaluations performed (one per reverse step). */
  nfe: number;
  seed: number;
}

function upsampleNearest(values: readonly number[], fromSize: number, toSize: number): number[] {
  const out = new Array<number>(toSize * toSize);
  for (let y = 0; y < toSize; y += 1) {
    const sy = Math.min(fromSize - 1, Math.floor((y * fromSize) / toSize));
    for (let x = 0; x < toSize; x += 1) {
      const sx = Math.min(fromSize - 1, Math.floor((x * fromSize) / toSize));
      out[y * toSize + x] = values[sy * fromSize + sx] as number;
    }
  }
  return out;
}

/**
 * DDPM ancestral sampling with the pretrained denoiser. Deterministic
 * for a given seed. Frames are display-clamped copies; the sampler
 * state itself is unclamped (standard DDPM state lives in R^d).
 */
export function samplePretrainedDiffusion(
  model: PretrainedDenoiser,
  options?: { seed?: number; frameEvery?: number },
): PretrainedSampleResult {
  const seed = options?.seed ?? 42;
  const frameEvery = options?.frameEvery ?? 10;
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) {
    throw new RangeError("Seed must be a 32-bit unsigned integer.");
  }
  if (!Number.isInteger(frameEvery) || frameEvery < 1 || frameEvery > 100) {
    throw new RangeError("frameEvery must be between 1 and 100.");
  }
  const random = createSeededRandom(seed);
  const { betas, alphaBars } = diffusionSchedule();
  const dim = PRETRAINED_IMAGE_SIZE * PRETRAINED_IMAGE_SIZE;
  let x = Array.from({ length: dim }, () => gaussian(random));
  const frames: PretrainedSampleResult["frames"] = [];
  let nfe = 0;
  const clampFrame = (values: readonly number[]) => values.map((v) => Math.max(-1, Math.min(1, v)));
  for (let t = PRETRAINED_DIFFUSION_CARD.timesteps - 1; t >= 0; t -= 1) {
    const eps = denoiseEpsilon(model, x, t);
    nfe += 1;
    const beta = betas[t] as number;
    const alpha = 1 - beta;
    const ab = alphaBars[t] as number;
    const abPrev = t > 0 ? (alphaBars[t - 1] as number) : 1;
    const sqrtAbPrev = Math.sqrt(abPrev);
    const coefX0 = (sqrtAbPrev * beta) / (1 - ab);
    const coefXt = (Math.sqrt(alpha) * (1 - abPrev)) / (1 - ab);
    const sigma = t > 0 ? Math.sqrt((beta * (1 - abPrev)) / (1 - ab)) : 0;
    const next = new Array<number>(dim);
    for (let i = 0; i < dim; i += 1) {
      const xi = x[i] as number;
      const ei = eps[i] as number;
      const x0pred = (xi - Math.sqrt(1 - ab) * ei) / Math.sqrt(ab);
      next[i] = coefX0 * x0pred + coefXt * xi + (sigma > 0 ? sigma * gaussian(random) : 0);
    }
    x = next;
    if (t % frameEvery === 0) {
      frames.push({ timestep: t, image: upsampleNearest(clampFrame(x), PRETRAINED_IMAGE_SIZE, PRETRAINED_DISPLAY_SIZE) });
    }
  }
  return { image: upsampleNearest(clampFrame(x), PRETRAINED_IMAGE_SIZE, PRETRAINED_DISPLAY_SIZE), frames, nfe, seed };
}

/**
 * Held-out sanity metric used by tests and honest labeling: mean
 * epsilon-prediction MSE of the pinned denoiser on seeded noisy
 * versions of fixture-shaped samples, against the zero predictor.
 */
export function denoiserNoisyBatchLoss(
  model: PretrainedDenoiser,
  samples: readonly number[][],
  seed: number,
): { loss: number; zeroBaseline: number } {
  const random = createSeededRandom(seed);
  const { alphaBars } = diffusionSchedule();
  let loss = 0;
  let baseline = 0;
  let count = 0;
  for (const x0 of samples) {
    const t = Math.floor(random() * PRETRAINED_DIFFUSION_CARD.timesteps);
    const ab = alphaBars[t] as number;
    const sqrtAb = Math.sqrt(ab);
    const sqrt1mAb = Math.sqrt(1 - ab);
    const noise = Array.from({ length: x0.length }, () => gaussian(random));
    const xt = x0.map((v, i) => sqrtAb * v + sqrt1mAb * (noise[i] as number));
    const predicted = denoiseEpsilon(model, xt, t);
    for (let i = 0; i < xt.length; i += 1) {
      const err = (predicted[i] as number) - (noise[i] as number);
      loss += err * err;
      baseline += (noise[i] as number) ** 2;
      count += 1;
    }
  }
  return { loss: loss / Math.max(1, count), zeroBaseline: baseline / Math.max(1, count) };
}
