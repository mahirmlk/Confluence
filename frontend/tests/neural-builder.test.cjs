const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const { validateArchitecture } = require("../src/app/labs/neural/nn-builder-spec.cjs");
const { buildModel, trainBuiltArchitecture } = require("../src/app/labs/neural/nn-builder-engine.cjs");

test("shape propagation and parameter accounting are exact", () => {
  const result = validateArchitecture([
    { units: 8, activation: "tanh", dropout: 0 },
    { units: 4, activation: "relu", dropout: 0.2 },
  ]);
  assert.equal(result.ok, true);
  assert.deepEqual(result.summary.shapes, [[2, 8], [8, 4], [4, 1]]);
  // (2*8+8) + (8*4+4) + (4*1+1) = 24 + 36 + 5
  assert.deepEqual(result.summary.paramCounts, [24, 36, 5]);
  assert.equal(result.summary.totalParams, 65);
  assert.equal(result.summary.memoryBytes, 65 * 4);
});

test("invalid architectures report every violation without throwing", () => {
  const empty = validateArchitecture([]);
  assert.equal(empty.ok, false);
  assert.match(empty.errors.join(" "), /at least one hidden layer/);

  const bad = validateArchitecture([
    { units: 1, activation: "gelu", dropout: 0.9 },
    { units: 99, activation: "tanh", dropout: 0 },
    { units: 4, activation: "relu", dropout: 0 },
    { units: 4, activation: "relu", dropout: 0 },
    { units: 4, activation: "relu", dropout: 0 },
  ]);
  assert.equal(bad.ok, false);
  const joined = bad.errors.join(" ");
  assert.match(joined, /units must be an integer from 2 to 32/);
  assert.match(joined, /activation must be one of/);
  assert.match(joined, /dropout must be between 0 and 0\.5/);
  assert.match(joined, /At most 4 hidden layers/);
});

test("built TF model matches the declared shapes and disposes cleanly", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const before = tf.memory().numTensors;
  const { model, summary } = buildModel([
    { units: 6, activation: "relu", dropout: 0.1 },
    { units: 3, activation: "tanh", dropout: 0 },
  ], 42);
  try {
    assert.deepEqual(summary.shapes, [[2, 6], [6, 3], [3, 1]]);
    assert.equal(model.layers.length, 4); // dense, dropout, dense, output
    const input = tf.tensor2d([[0.5, -0.5]]);
    const output = model.predict(input);
    assert.deepEqual(output.shape, [1, 1]);
    const value = output.dataSync()[0];
    assert.ok(value >= 0 && value <= 1);
    input.dispose();
    output.dispose();
  } finally {
    model.dispose();
  }
  assert.equal(tf.memory().numTensors, before);
});

test("builder training learns XOR with a two-hidden-layer spec", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const tensorsBefore = tf.memory().numTensors;
  const result = await trainBuiltArchitecture({
    layers: [
      { units: 8, activation: "tanh", dropout: 0 },
      { units: 4, activation: "relu", dropout: 0 },
    ],
    epochs: 30,
    batchSize: 16,
    learningRate: 0.08,
    optimizer: "adam",
    seed: 42,
    sampleCount: 160,
  });
  assert.equal(result.history.length, 30);
  assert.ok(result.history.at(-1).validation_loss < result.history[0].validation_loss);
  assert.ok(result.history.at(-1).validation_accuracy >= 0.85);
  assert.equal(result.architecture.totalParams, 24 + 36 + 5);
  assert.equal(result.selected_forward, null); // multi-layer: inspection is 2-layer-only, honestly null
  assert.ok(result.selected_gradient_norms.every((norm) => Number.isFinite(norm)));
  assert.equal(tf.memory().numTensors, tensorsBefore);
});

test("single tanh layer without dropout exposes selected forward inspection", async () => {
  const result = await trainBuiltArchitecture({
    layers: [{ units: 3, activation: "tanh", dropout: 0 }],
    epochs: 10,
    batchSize: 16,
    learningRate: 0.05,
    optimizer: "sgd",
    seed: 19,
    sampleCount: 40,
  });
  assert.notEqual(result.selected_forward, null);
  assert.equal(result.selected_forward.hiddenActivation.length, 3);
});

test("invalid budgets and architectures reject before training", async () => {
  await assert.rejects(
    trainBuiltArchitecture({
      layers: [{ units: 4, activation: "tanh", dropout: 0 }],
      epochs: 5, batchSize: 16, learningRate: 0.08, optimizer: "adam", seed: 42, sampleCount: 160,
    }),
    /Epochs must be between/,
  );
  await assert.rejects(
    trainBuiltArchitecture({
      layers: [{ units: 99, activation: "tanh", dropout: 0 }],
      epochs: 30, batchSize: 16, learningRate: 0.08, optimizer: "adam", seed: 42, sampleCount: 160,
    }),
    /units must be an integer/,
  );
});

test("builder section is wired through its dedicated worker without network calls", () => {
  const section = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/NeuralBuilderSection.tsx"), "utf8");
  const worker = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/builder.worker.ts"), "utf8");
  const lab = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/NeuralLab.tsx"), "utf8");
  assert.match(section, /validateArchitecture/u);
  assert.match(section, /builder\.worker\.ts/u);
  assert.match(section, /Add hidden layer/u);
  assert.doesNotMatch(section, /fetch\(/u);
  assert.match(worker, /trainBuiltArchitecture/u);
  assert.match(lab, /NeuralBuilderSection/u);
});
