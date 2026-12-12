const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const {
  learningRateAtEpoch,
  trainBuiltArchitecture,
  validateGradientClip,
} = require("../src/app/labs/neural/nn-builder-engine.cjs");
const {
  trainSequence,
} = require("../src/app/labs/neural/nn-sequence-engine.cjs");

const BASE = {
  layers: [{ units: 8, activation: "tanh", dropout: 0 }],
  epochs: 20,
  batchSize: 32,
  learningRate: 0.1,
  optimizer: "adam",
  seed: 42,
  sampleCount: 160,
};

test("pure LR schedules: constant, step, exponential, cosine endpoints and monotonicity", () => {
  assert.equal(learningRateAtEpoch("constant", 0.2, 99, 100), 0.2);
  assert.equal(learningRateAtEpoch(undefined, 0.2, 5, 100), 0.2);
  assert.ok(Math.abs(learningRateAtEpoch("step", 0.2, 9, 100, { decay: 0.5, stepEpochs: 10 }) - 0.2) < 1e-12);
  assert.ok(Math.abs(learningRateAtEpoch("step", 0.2, 10, 100, { decay: 0.5, stepEpochs: 10 }) - 0.1) < 1e-12);
  assert.ok(Math.abs(learningRateAtEpoch("step", 0.2, 25, 100, { decay: 0.5, stepEpochs: 10 }) - 0.05) < 1e-12);
  assert.ok(Math.abs(learningRateAtEpoch("exponential", 0.2, 10, 100, { decay: 0.9 }) - 0.2 * 0.9 ** 10) < 1e-12);
  assert.ok(Math.abs(learningRateAtEpoch("cosine", 0.2, 0, 100) - 0.2) < 1e-12);
  assert.ok(Math.abs(learningRateAtEpoch("cosine", 0.2, 50, 100) - 0.1) < 1e-12);
  assert.ok(Math.abs(learningRateAtEpoch("cosine", 0.2, 100, 100)) < 1e-12);
  const cosine = Array.from({ length: 21 }, (_, e) => learningRateAtEpoch("cosine", 0.2, e, 20));
  assert.ok(cosine.every((v, i) => i === 0 || v <= cosine[i - 1] + 1e-15), "cosine is non-increasing");
  assert.throws(() => learningRateAtEpoch("linear", 0.2, 0, 10), /Unknown LR schedule/);
  assert.throws(() => learningRateAtEpoch("step", 0.2, 0, 10, { decay: 0 }), /decay/);
  assert.throws(() => learningRateAtEpoch("step", 0.2, 0, 10, { stepEpochs: 0 }), /step epochs/);
  assert.throws(() => learningRateAtEpoch("constant", 2, 0, 10), /Learning rate/);
});

test("gradient clip validation accepts bounded modes and rejects the rest", () => {
  assert.equal(validateGradientClip(undefined), null);
  assert.equal(validateGradientClip(null), null);
  assert.deepEqual(validateGradientClip({ mode: "value", maxValue: 0.5 }), { mode: "value", maxValue: 0.5 });
  assert.deepEqual(validateGradientClip({ mode: "globalNorm", maxNorm: 1 }), { mode: "globalNorm", maxNorm: 1 });
  assert.throws(() => validateGradientClip({ mode: "norm", maxNorm: 1 }), /clip mode/);
  assert.throws(() => validateGradientClip({ mode: "value", maxValue: 0 }), /maxValue/);
  assert.throws(() => validateGradientClip({ mode: "globalNorm", maxNorm: 1000 }), /maxNorm/);
  assert.throws(() => validateGradientClip("yes"), /must be null/);
});

test("cosine schedule reaches high accuracy with per-epoch LR recorded and no tensor leak", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const before = tf.memory().numTensors;
  const result = await trainBuiltArchitecture({ ...BASE, lrSchedule: "cosine" });
  assert.ok(result.history[0].learning_rate > result.history.at(-1).learning_rate);
  assert.ok(Math.abs(result.history[0].learning_rate - 0.1) < 1e-6);
  assert.ok(result.history.at(-1).validation_accuracy >= 0.9, `acc ${result.history.at(-1).validation_accuracy}`);
  assert.equal(result.history[0].gradient_clip_enabled, false);
  assert.equal(result.history[0].gradient_clip_fraction, 0);
  assert.equal(tf.memory().numTensors, before);
});

test("step schedule actually retunes SGD (cached-tensor LR) and steps down on schedule", async () => {
  const before = tf.memory().numTensors;
  const result = await trainBuiltArchitecture({
    ...BASE, optimizer: "sgd", lrSchedule: "step", lrDecay: 0.5, lrStepEpochs: 5, epochs: 15,
  });
  const lrs = result.history.map((row) => row.learning_rate);
  assert.ok(Math.abs(lrs[0] - 0.1) < 1e-6 && Math.abs(lrs[4] - 0.1) < 1e-6);
  assert.ok(Math.abs(lrs[5] - 0.05) < 1e-6 && Math.abs(lrs[10] - 0.025) < 1e-6, `lrs ${lrs.slice(0, 12)}`);
  assert.equal(tf.memory().numTensors, before);
});

test("value and global-norm clipping alter tiny-threshold steps, still learn, and leak nothing", async () => {
  const valueBefore = tf.memory().numTensors;
  const valueRun = await trainBuiltArchitecture({
    ...BASE, optimizer: "momentum", gradientClip: { mode: "value", maxValue: 0.001 }, epochs: 15,
  });
  assert.ok(valueRun.history.every((row) => row.gradient_clip_enabled));
  assert.ok(valueRun.history.at(-1).gradient_clip_fraction > 0.5, `clip fraction ${valueRun.history.at(-1).gradient_clip_fraction}`);
  assert.ok(Number.isFinite(valueRun.history.at(-1).validation_loss));
  assert.equal(tf.memory().numTensors, valueBefore, "value clipping path restores tensor count");

  const normBefore = tf.memory().numTensors;
  const normRun = await trainBuiltArchitecture({
    ...BASE, optimizer: "adamw", gradientClip: { mode: "globalNorm", maxNorm: 0.001 }, epochs: 15, lrSchedule: "exponential", lrDecay: 0.95,
  });
  assert.ok(normRun.history[0].gradient_clip_fraction > 0.5, "early steps clip at the tiny norm bound");
  assert.ok(normRun.history.some((row) => row.gradient_clip_fraction > 0.5));
  assert.ok(normRun.history[0].learning_rate > normRun.history.at(-1).learning_rate);
  assert.equal(tf.memory().numTensors, normBefore, "global-norm clipping path restores tensor count");
});

test("invalid schedule/clip configs reject before training", async () => {
  await assert.rejects(trainBuiltArchitecture({ ...BASE, lrSchedule: "linear" }), /Unknown LR schedule/);
  await assert.rejects(trainBuiltArchitecture({ ...BASE, lrDecay: 2 }), /decay/);
  await assert.rejects(trainBuiltArchitecture({ ...BASE, gradientClip: { mode: "value", maxValue: 0 } }), /maxValue/);
  await assert.rejects(trainBuiltArchitecture({ ...BASE, gradientClip: { mode: "nope" } }), /clip mode/);
});

test("GRU learns first-token recall at length 12 with finite BPTT gradients and no leak", async () => {
  const before = tf.memory().numTensors;
  const result = await trainSequence({
    cellType: "gru", units: 16, epochs: 30, batchSize: 32, learningRate: 0.05,
    optimizer: "adam", seed: 42, sequenceLength: 12, sampleCount: 256,
  });
  assert.equal(result.hidden_states, null, "gated-cell states honestly omitted like LSTM");
  assert.equal(result.manual_probability, null);
  assert.ok(result.history.at(-1).validation_accuracy >= 0.9);
  assert.equal(result.input_gradient_norms.length, 12);
  assert.ok(result.input_gradient_norms.every((v) => Number.isFinite(v) && v >= 0));
  assert.equal(tf.memory().numTensors, before);
  await assert.rejects(trainSequence({
    cellType: "rnn", units: 16, epochs: 30, batchSize: 32, learningRate: 0.05,
    optimizer: "adam", seed: 42, sequenceLength: 8, sampleCount: 256,
  }), /Unknown cell type/);
});

test("builder and sequence UIs expose the new controls through their workers", () => {
  const base = "../src/app/labs/neural";
  const section = fs.readFileSync(path.join(__dirname, base, "NeuralBuilderSection.tsx"), "utf8");
  const worker = fs.readFileSync(path.join(__dirname, base, "builder.worker.ts"), "utf8");
  const sequenceSection = fs.readFileSync(path.join(__dirname, base, "NeuralSequenceSection.tsx"), "utf8");
  assert.match(section, /lrSchedule/u);
  assert.match(section, /gradientClip/u);
  assert.match(section, /cosine/u);
  assert.match(worker, /validateScheduleFields/u);
  assert.match(worker, /validateGradientClip/u);
  assert.match(sequenceSection, /"gru"/u);
  assert.match(sequenceSection, /GRU/u);
});
