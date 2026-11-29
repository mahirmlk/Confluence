const test = require("node:test");
const assert = require("node:assert/strict");
const tf = require("@tensorflow/tfjs");
const {
  inspectSample,
  makeXorDataset,
  stratifiedSplit,
  trainXor,
} = require("../src/app/labs/neural/neural-engine.cjs");

test("the seeded XOR fixture is reproducible and balanced", () => {
  const first = makeXorDataset(160, 42);
  const second = makeXorDataset(160, 42);
  assert.deepEqual(first, second);
  assert.equal(first.filter((sample) => sample.label === 0).length, 80);
  assert.equal(first.filter((sample) => sample.label === 1).length, 80);
});

test("the validation split is stratified and does not reuse training samples", () => {
  const samples = makeXorDataset(160, 42);
  const { train, validation } = stratifiedSplit(samples, 42);
  assert.equal(train.length + validation.length, samples.length);
  assert.equal(new Set([...train, ...validation].map((sample) => sample.id)).size, samples.length);
  assert.equal(validation.filter((sample) => sample.label === 0).length, 16);
  assert.equal(validation.filter((sample) => sample.label === 1).length, 16);
});

test("live TensorFlow.js training learns XOR and exposes real forward/backward values", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const tensorsBeforeTraining = tf.memory().numTensors;
  const events = [];
  const result = await trainXor({
    hiddenUnits: 4,
    epochs: 30,
    batchSize: 16,
    learningRate: 0.08,
    optimizer: "adam",
    seed: 42,
    sampleCount: 160,
  }, (event) => events.push(event));

  assert.equal(result.runtime.tensorflowjs_version, "4.22.0");
  assert.equal(result.runtime.backend, "cpu");
  assert.equal(result.history.length, 30);
  assert.ok(result.history.at(-1).validation_loss < result.history[0].validation_loss);
  assert.ok(result.history.at(-1).validation_accuracy >= 0.9);
  assert.ok(result.selected_gradient_norms.every((norm) => Number.isFinite(norm) && norm > 0));
  assert.deepEqual(result.selected_forward.hiddenActivation.length, 4);
  assert.ok(result.selected_forward.probability >= 0 && result.selected_forward.probability <= 1);
  assert.equal(events.filter((event) => event.type === "dataset").length, 1);
  assert.equal(events.filter((event) => event.type === "epoch").length, 30);
  assert.equal(tf.memory().numTensors, tensorsBeforeTraining, "the model and intermediate tensors are disposed after training");
  const datasetEvent = events.find((event) => event.type === "dataset");
  assert.equal(datasetEvent.training_ids.length, result.train_count);
  assert.equal(datasetEvent.validation_ids.length, result.validation_count);
  assert.equal(new Set([...datasetEvent.training_ids, ...datasetEvent.validation_ids]).size, 160);

  const recomputed = inspectSample(result.weights, result.selected_sample);
  assert.ok(Math.abs(recomputed.probability - result.selected_forward.probability) < 1e-12);
  assert.ok(recomputed.gradient_norms.every((norm, index) => Math.abs(norm - result.selected_gradient_norms[index]) < 1e-5));
});

test("training cancellation stops at an epoch boundary", async () => {
  let cancel = false;
  await assert.rejects(
    trainXor({
      hiddenUnits: 4,
      epochs: 100,
      batchSize: 16,
      learningRate: 0.08,
      optimizer: "adam",
      seed: 42,
      sampleCount: 160,
    }, (event) => {
      if (event.type === "epoch" && event.snapshot.epoch === 2) cancel = true;
    }, () => cancel),
    /Training canceled/,
  );
});

test("unsafe training budgets are rejected before model construction", async () => {
  await assert.rejects(
    trainXor({ hiddenUnits: 256, epochs: 100, batchSize: 16, learningRate: 0.08, optimizer: "adam", seed: 42 }),
    /Hidden units must be between/,
  );
});
