"use strict";

/**
 * Pretrain the lab's learned denoiser (reproducible provenance for
 * assets/pretrained-denoiser.json).
 *
 * Run from the repo root after `pnpm install`:
 *   node packages/generative-core/scripts/train-pretrained-denoiser.cjs
 *
 * Dataset: seeded procedural 16x16 shapes (jittered bars/plus, same
 * generator family as the vision lab fixture), scaled to [-1, 1].
 * Objective: DDPM epsilon-prediction, T=100 linear-beta schedule.
 * The denoiser is an MLP (pixels ++ sinusoidal time embedding ->
 * hidden -> hidden -> epsilon) — chosen because its training steps
 * are fast and its pure-JS inference is an exact matvec replay.
 * The shipped artifact is this training run's weights, rounded to
 * 4 decimals; its sha256 is printed and pinned in the TS module.
 * This is a small model pretrained on synthetic fixture data for
 * teaching replay — not a foundation image model, and no external
 * weights are involved. The run refuses to write an artifact whose
 * held-in loss is not at least 25% below the zero predictor.
 */

const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

let tf;
try {
  tf = require("@tensorflow/tfjs");
} catch {
  tf = require("../../../frontend/node_modules/@tensorflow/tfjs");
}

const IMAGE_SIZE = 16;
const NATIVE_SIZE = 8;
const DIM = NATIVE_SIZE * NATIVE_SIZE;
const TRAIN_SEED = 20261213;
const SAMPLE_COUNT = 800;
const EPOCHS = 320;
const BATCH_SIZE = 64;
const LEARNING_RATE = 0.001;
const HIDDEN = 256;
const TIME_DIM = 16;
const TIMESTEPS = 100;
const BETA_START = 0.0001;
const BETA_END = 0.02;

function createRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state * 1664525 + 1013904223) >>> 0;
    return state / 4294967296;
  };
}

function makeShapeDataset(sampleCount, seed) {
  const random = createRandom(seed);
  const samples = [];
  for (let index = 0; index < sampleCount; index += 1) {
    const label = index % 3;
    const pixels = new Array(IMAGE_SIZE * IMAGE_SIZE).fill(0);
    const x0 = 2 + Math.floor(random() * 4);
    const y0 = 2 + Math.floor(random() * 4);
    const len = 6 + Math.floor(random() * 5);
    const th = 2 + Math.floor(random() * 2);
    const paint = (r, c) => {
      if (r >= 0 && r < IMAGE_SIZE && c >= 0 && c < IMAGE_SIZE) pixels[r * IMAGE_SIZE + c] = 1;
    };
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
    // Native model resolution is 8x8: 2x2-average downsample, then [-1, 1].
    const down = new Array(NATIVE_SIZE * NATIVE_SIZE).fill(0);
    for (let y = 0; y < IMAGE_SIZE; y += 1) {
      for (let x = 0; x < IMAGE_SIZE; x += 1) {
        down[Math.floor(y / 2) * NATIVE_SIZE + Math.floor(x / 2)] += noisy[y * IMAGE_SIZE + x] / 4;
      }
    }
    samples.push(down.map((v) => v * 2 - 1));
  }
  return samples;
}

function timestepEmbedding(t, dim) {
  const out = new Array(dim).fill(0);
  for (let i = 0; i < dim / 2; i += 1) {
    const freq = Math.exp((-Math.log(10000) * i) / (dim / 2));
    const angle = t * freq;
    out[2 * i] = Math.sin(angle);
    out[2 * i + 1] = Math.cos(angle);
  }
  return out;
}

function buildSchedule() {
  const alphaBars = [];
  let alphaBar = 1;
  for (let t = 0; t < TIMESTEPS; t += 1) {
    const beta = BETA_START + ((BETA_END - BETA_START) * t) / Math.max(1, TIMESTEPS - 1);
    alphaBar *= 1 - beta;
    alphaBars.push(alphaBar);
  }
  return alphaBars;
}

function gaussian(random) {
  let u = 0;
  do { u = random(); } while (u === 0);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

async function main() {
  await tf.setBackend("cpu");
  await tf.ready();
  const alphaBars = buildSchedule();
  const data = makeShapeDataset(SAMPLE_COUNT, TRAIN_SEED);
  const random = createRandom(TRAIN_SEED ^ 0x51ab);
  const embeddings = Array.from({ length: TIMESTEPS }, (_, t) => timestepEmbedding(t, TIME_DIM));

  const model = tf.sequential();
  model.add(tf.layers.dense({ inputShape: [DIM + TIME_DIM], units: HIDDEN, activation: "relu", kernelInitializer: tf.initializers.glorotUniform({ seed: 101 }), name: "fc1" }));
  model.add(tf.layers.dense({ units: HIDDEN, activation: "relu", kernelInitializer: tf.initializers.glorotUniform({ seed: 202 }), name: "fc2" }));
  model.add(tf.layers.dense({ units: DIM, kernelInitializer: tf.initializers.glorotUniform({ seed: 303 }), name: "fc3" }));
  const optimizer = tf.train.adam(LEARNING_RATE);
  model.compile({ optimizer, loss: "meanSquaredError" });

  let finalLoss = Number.NaN;
  let baselineLoss = 0;
  let baselineCount = 0;

  for (let epoch = 0; epoch < EPOCHS; epoch += 1) {
    // Cosine decay to 10% of the initial rate. (This TF.js build's
    // Adam has no setLearningRate; learningRate is a plain property
    // read on every applyGradients, so assign it directly.)
    const lr = LEARNING_RATE * (0.1 + 0.9 * 0.5 * (1 + Math.cos((Math.PI * epoch) / EPOCHS)));
    optimizer.learningRate = lr;
    let epochLoss = 0;
    let batches = 0;
    for (let start = 0; start < data.length; start += BATCH_SIZE) {
      const batch = data.slice(start, start + BATCH_SIZE);
      const xs = [];
      const ys = [];
      for (const x0 of batch) {
        const t = Math.floor(random() * TIMESTEPS);
        const ab = alphaBars[t];
        const sqrtAb = Math.sqrt(ab);
        const sqrt1mAb = Math.sqrt(1 - ab);
        const noise = Array.from({ length: DIM }, () => gaussian(random));
        xs.push([...x0.map((v, i) => sqrtAb * v + sqrt1mAb * noise[i]), ...embeddings[t]]);
        ys.push(noise);
        baselineLoss += noise.reduce((s, v) => s + v * v, 0) / DIM;
        baselineCount += 1;
      }
      const xTensor = tf.tensor2d(xs);
      const yTensor = tf.tensor2d(ys);
      try {
        const history = await model.trainOnBatch(xTensor, yTensor);
        epochLoss += Number(history);
        batches += 1;
      } finally {
        xTensor.dispose();
        yTensor.dispose();
      }
    }
    finalLoss = epochLoss / Math.max(1, batches);
    if (!Number.isFinite(finalLoss)) {
      throw new Error(`Training diverged to NaN at epoch ${epoch + 1}; lower the learning rate.`);
    }
    if ((epoch + 1) % 40 === 0 || epoch === 0) {
      console.log(`epoch ${epoch + 1}/${EPOCHS} loss=${finalLoss.toFixed(5)} lr=${lr.toFixed(5)}`);
    }
  }
  baselineLoss /= Math.max(1, baselineCount);
  console.log(`final train loss=${finalLoss.toFixed(5)} zero-baseline=${baselineLoss.toFixed(5)}`);
  if (!(finalLoss < baselineLoss * 0.75)) {
    throw new Error(`Denoiser did not beat 75% of zero baseline (${finalLoss} vs ${baselineLoss}); refusing to ship artifact.`);
  }

  const round4 = (values) => Array.from(values, (v) => Math.round(v * 1e4) / 1e4);
  const layers = {};
  for (const layer of model.layers) {
    const [kernel, bias] = layer.getWeights();
    layers[layer.name] = {
      kernel: round4(kernel.dataSync()),
      kernelShape: kernel.shape,
      bias: round4(bias.dataSync()),
    };
  }
  const artifact = {
    format: "confluence-pretrained-denoiser-v3",
    meta: {
      architecture: `mlp(${DIM}+${TIME_DIM} -> ${HIDDEN} relu -> ${HIDDEN} relu -> ${DIM})`,
      imageSize: NATIVE_SIZE,
      timeDim: TIME_DIM,
      hiddenDim: HIDDEN,
      timesteps: TIMESTEPS,
      betaStart: BETA_START,
      betaEnd: BETA_END,
      trainingSeed: TRAIN_SEED,
      datasetSize: SAMPLE_COUNT,
      epochs: EPOCHS,
      finalTrainLoss: Math.round(finalLoss * 1e6) / 1e6,
      zeroBaselineLoss: Math.round(baselineLoss * 1e6) / 1e6,
      provenance: "Trained by scripts/train-pretrained-denoiser.cjs on seeded synthetic shapes; synthetic fixture weights, no external model.",
    },
    layers,
  };
  const outPath = path.resolve(__dirname, "../assets/pretrained-denoiser.json");
  fs.mkdirSync(path.dirname(outPath), { recursive: true });
  const text = JSON.stringify(artifact);
  fs.writeFileSync(outPath, text);
  const sha = crypto.createHash("sha256").update(text).digest("hex");
  console.log(`wrote ${path.relative(process.cwd(), outPath)} (${text.length} bytes)`);
  console.log(`sha256=${sha}`);
  model.dispose();
}

main().catch((error) => {
  console.error(error);
  process.exit(1);
});
