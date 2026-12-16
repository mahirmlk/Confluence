const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const {
  INITIALIZERS,
  NORMALIZATIONS,
  buildModel,
  trainBuiltArchitecture,
} = require("../src/app/labs/neural/nn-builder-engine.cjs");

const BASE = {
  layers: [{ units: 8, activation: "tanh", dropout: 0 }],
  epochs: 40,
  batchSize: 16,
  learningRate: 0.08,
  optimizer: "adam",
  seed: 42,
  sampleCount: 160,
};

test("zeros initialization traps symmetry at chance while random inits learn XOR", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const before = tf.memory().numTensors;
  const zeros = await trainBuiltArchitecture({ ...BASE, initializer: "zeros" });
  const zerosAcc = zeros.history.at(-1).validation_accuracy;
  assert.ok(zerosAcc < 0.65, `zeros init should stay near chance, got ${zerosAcc}`);
  assert.equal(zeros.runtime.initializer, "zeros");
  assert.equal(zeros.runtime.normalization, "none");
  for (const initializer of ["glorotUniform", "heNormal", "orthogonal"]) {
    const result = await trainBuiltArchitecture({ ...BASE, initializer });
    assert.ok(result.history.at(-1).validation_accuracy >= 0.95, `${initializer} acc ${result.history.at(-1).validation_accuracy}`);
    assert.equal(result.runtime.initializer, initializer);
  }
  assert.equal(tf.memory().numTensors, before, "initialization variants leak no tensors");
});

test("batch and layer normalization learn XOR and record provenance; combined with heNormal too", async () => {
  const before = tf.memory().numTensors;
  for (const normalization of ["batch", "layer"]) {
    const result = await trainBuiltArchitecture({ ...BASE, normalization });
    assert.ok(result.history.at(-1).validation_accuracy >= 0.95, `${normalization} acc`);
    assert.equal(result.runtime.normalization, normalization);
  }
  const combined = await trainBuiltArchitecture({ ...BASE, normalization: "batch", initializer: "heNormal" });
  assert.ok(combined.history.at(-1).validation_accuracy >= 0.95);
  assert.equal(tf.memory().numTensors, before);
});

test("buildModel inserts norm+activation layers only when requested and validates names", () => {
  const plain = buildModel(BASE.layers, 42);
  assert.deepEqual(plain.model.layers.map((l) => l.name), ["hidden_1", "output_sigmoid"]);
  plain.model.dispose();
  const normed = buildModel(BASE.layers, 42, { normalization: "layer" });
  assert.deepEqual(normed.model.layers.map((l) => l.name), ["hidden_1", "norm_1", "activation_1", "output_sigmoid"]);
  normed.model.dispose();
  assert.deepEqual([...NORMALIZATIONS], ["none", "batch", "layer"]);
  assert.deepEqual([...INITIALIZERS], ["glorotUniform", "heNormal", "orthogonal", "zeros"]);
  assert.throws(() => buildModel(BASE.layers, 42, { normalization: "instance" }), /Unknown normalization/);
  assert.throws(() => buildModel(BASE.layers, 42, { initializer: "xavier" }), /Unknown initializer/);
});

test("invalid normalization/initializer configs reject before training", async () => {
  await assert.rejects(trainBuiltArchitecture({ ...BASE, normalization: "instance" }), /Unknown normalization/);
  await assert.rejects(trainBuiltArchitecture({ ...BASE, initializer: "kaiming" }), /Unknown initializer/);
});

test("builder UI and worker expose normalization and initializer controls", () => {
  const base = "../src/app/labs/neural";
  const section = fs.readFileSync(path.join(__dirname, base, "NeuralBuilderSection.tsx"), "utf8");
  const worker = fs.readFileSync(path.join(__dirname, base, "builder.worker.ts"), "utf8");
  assert.match(section, /normalization/u);
  assert.match(section, /initializer/u);
  assert.match(section, /zeros \(symmetry trap\)/u);
  assert.match(worker, /NORMALIZATIONS\.includes/u);
  assert.match(worker, /INITIALIZERS\.includes/u);
});
