"use strict";
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS keeps the pure engine directly executable by the Node reference tests. */

const tf = require("@tensorflow/tfjs");
const { inspectSample } = require("./neural-inspection.cjs");

function createRandom(seed) {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

function makeXorDataset(sampleCount = 160, seed = 42) {
  if (!Number.isInteger(sampleCount) || sampleCount < 40 || sampleCount > 512) {
    throw new RangeError("XOR sample count must be between 40 and 512.");
  }
  const random = createRandom(seed);
  const centers = [
    { x: -0.78, y: -0.78, label: 0 },
    { x: 0.78, y: 0.78, label: 0 },
    { x: -0.78, y: 0.78, label: 1 },
    { x: 0.78, y: -0.78, label: 1 },
  ];
  const samples = Array.from({ length: sampleCount }, (_, index) => {
    const center = centers[index % centers.length];
    return {
      x: center.x + (random() - 0.5) * 0.46,
      y: center.y + (random() - 0.5) * 0.46,
      label: center.label,
      id: index,
    };
  });
  for (let i = samples.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [samples[i], samples[j]] = [samples[j], samples[i]];
  }
  return samples;
}

function stratifiedSplit(samples, seed, validationFraction = 0.2) {
  const random = createRandom(seed ^ 0x9e3779b9);
  const groups = [samples.filter((sample) => sample.label === 0), samples.filter((sample) => sample.label === 1)];
  const train = [];
  const validation = [];
  for (const group of groups) {
    for (let i = group.length - 1; i > 0; i--) {
      const j = Math.floor(random() * (i + 1));
      [group[i], group[j]] = [group[j], group[i]];
    }
    const validationSize = Math.max(1, Math.floor(group.length * validationFraction));
    validation.push(...group.slice(0, validationSize));
    train.push(...group.slice(validationSize));
  }
  return { train, validation };
}

function binaryMetrics(probabilities, targets) {
  let loss = 0;
  let correct = 0;
  const epsilon = 1e-7;
  for (let i = 0; i < targets.length; i++) {
    const probability = Math.min(1 - epsilon, Math.max(epsilon, probabilities[i]));
    const target = targets[i];
    loss -= target * Math.log(probability) + (1 - target) * Math.log(1 - probability);
    if ((probability >= 0.5 ? 1 : 0) === target) correct++;
  }
  return { loss: loss / targets.length, accuracy: correct / targets.length };
}

function collectWeights(model) {
  return model.layers.map((layer) => ({
    name: layer.name,
    weights: layer.getWeights().map((tensor) => ({
      shape: tensor.shape,
      values: Array.from(tensor.dataSync()),
    })),
  }));
}

function gradientNorms(model, sample) {
  const input = tf.tensor2d([[sample.x, sample.y]]);
  const target = tf.tensor2d([[sample.label]]);
  const variables = model.layers.flatMap((layer) =>
    layer.trainableWeights.map((weight) => weight.val)
  );
  const { value, grads } = tf.variableGrads(() => {
    const output = model.predict(input);
    return tf.losses.logLoss(target, output).mean();
  }, variables);
  const norms = model.layers.map((layer) => {
    const sumSquares = layer.trainableWeights.reduce((sum, weight) => {
      const gradient = grads[weight.val.name];
      return sum + (gradient ? tf.tidy(() => gradient.square().sum().dataSync()[0]) : 0);
    }, 0);
    return Math.sqrt(sumSquares);
  });
  value.dispose();
  Object.values(grads).forEach((gradient) => gradient.dispose());
  input.dispose();
  target.dispose();
  return norms;
}

async function computeDecisionGrid(model, resolution = 32) {
  const points = [];
  for (let row = 0; row < resolution; row++) {
    const y = 1.5 - (row / (resolution - 1)) * 3;
    for (let column = 0; column < resolution; column++) {
      const x = -1.5 + (column / (resolution - 1)) * 3;
      points.push([x, y]);
    }
  }
  const input = tf.tensor2d(points);
  const output = model.predict(input);
  const values = Float32Array.from(await output.data());
  input.dispose();
  output.dispose();
  return values;
}

async function trainXor(config, emit = () => {}, shouldCancel = () => false) {
  if (config.hiddenUnits < 2 || config.hiddenUnits > 16) throw new RangeError("Hidden units must be between 2 and 16.");
  if (config.epochs < 10 || config.epochs > 200) throw new RangeError("Epochs must be between 10 and 200.");
  if (config.batchSize < 4 || config.batchSize > 64) throw new RangeError("Batch size must be between 4 and 64.");
  if (!(config.learningRate >= 0.001 && config.learningRate <= 0.3)) throw new RangeError("Learning rate must be between 0.001 and 0.3.");

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeXorDataset(config.sampleCount ?? 160, config.seed);
  const { train, validation } = stratifiedSplit(dataset, config.seed);
  const xTrain = tf.tensor2d(train.map((sample) => [sample.x, sample.y]));
  const yTrain = tf.tensor2d(train.map((sample) => [sample.label]));
  const xValidation = tf.tensor2d(validation.map((sample) => [sample.x, sample.y]));
  const yValidation = tf.tensor2d(validation.map((sample) => [sample.label]));
  const model = tf.sequential({ name: "xor-mlp" });
  model.add(tf.layers.dense({
    name: "hidden_tanh",
    inputShape: [2],
    units: config.hiddenUnits,
    activation: "tanh",
    kernelInitializer: tf.initializers.glorotUniform({ seed: config.seed }),
    biasInitializer: "zeros",
  }));
  model.add(tf.layers.dense({
    name: "output_sigmoid",
    units: 1,
    activation: "sigmoid",
    kernelInitializer: tf.initializers.glorotUniform({ seed: config.seed + 1 }),
    biasInitializer: "zeros",
  }));
  const optimizer = config.optimizer === "sgd"
    ? tf.train.sgd(config.learningRate)
    : tf.train.adam(config.learningRate);
  model.compile({ optimizer, loss: "binaryCrossentropy" });
  const random = createRandom(config.seed ^ 0xa511e9b3);
  const history = [];
  const rowsPerBatch = config.batchSize;
  emit({
    type: "dataset",
    dataset,
    train_count: train.length,
    validation_count: validation.length,
    training_ids: train.map((sample) => sample.id),
    validation_ids: validation.map((sample) => sample.id),
  });

  try {
    for (let epoch = 0; epoch < config.epochs; epoch++) {
      if (shouldCancel()) throw new Error("Training canceled.");
      const shuffled = [...train];
      for (let i = shuffled.length - 1; i > 0; i--) {
        const j = Math.floor(random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      for (let start = 0; start < shuffled.length; start += rowsPerBatch) {
        if (shouldCancel()) throw new Error("Training canceled.");
        const batch = shuffled.slice(start, Math.min(start + rowsPerBatch, shuffled.length));
        const xBatch = tf.tensor2d(batch.map((sample) => [sample.x, sample.y]));
        const yBatch = tf.tensor2d(batch.map((sample) => [sample.label]));
        try {
          await model.trainOnBatch(xBatch, yBatch);
        } finally {
          xBatch.dispose();
          yBatch.dispose();
        }
      }
      const trainPredictions = model.predict(xTrain);
      const validationPredictions = model.predict(xValidation);
      const trainValues = Array.from(await trainPredictions.data());
      const validationValues = Array.from(await validationPredictions.data());
      trainPredictions.dispose();
      validationPredictions.dispose();
      const trainMetrics = binaryMetrics(trainValues, train.map((sample) => sample.label));
      const validationMetrics = binaryMetrics(validationValues, validation.map((sample) => sample.label));
      const weights = collectWeights(model);
      const snapshot = {
        epoch: epoch + 1,
        train_loss: trainMetrics.loss,
        validation_loss: validationMetrics.loss,
        train_accuracy: trainMetrics.accuracy,
        validation_accuracy: validationMetrics.accuracy,
        weights,
      };
      history.push(snapshot);
      const decisionGrid = (epoch % 4 === 3 || epoch === config.epochs - 1)
        ? await computeDecisionGrid(model)
        : undefined;
      emit({ type: "epoch", snapshot, decision_grid: decisionGrid });
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
    const selected = train[0];
    const finalWeights = collectWeights(model);
    return {
      dataset,
      train_count: train.length,
      validation_count: validation.length,
      history,
      weights: finalWeights,
      selected_sample: selected,
      selected_forward: inspectSample(finalWeights, selected),
      selected_gradient_norms: gradientNorms(model, selected),
      runtime: {
        tensorflowjs_version: tf.version.tfjs,
        backend: tf.getBackend(),
        seed: config.seed,
      },
    };
  } finally {
    model.dispose();
    optimizer.dispose();
    xTrain.dispose();
    yTrain.dispose();
    xValidation.dispose();
    yValidation.dispose();
  }
}

async function probeRuntime() {
  await tf.setBackend("cpu");
  await tf.ready();
  const backend = tf.getBackend();
  const input = tf.tensor1d([1, 2, 3]);
  let checksum;
  try {
    const output = tf.tidy(() => input.square().sum());
    try {
      checksum = output.dataSync()[0];
    } finally {
      output.dispose();
    }
  } finally {
    input.dispose();
  }
  if (backend !== "cpu" || checksum !== 14) {
    throw new Error("TensorFlow.js CPU startup canary returned an unexpected result.");
  }
  return { backend, version: tf.version.tfjs, checksum };
}

module.exports = {
  binaryMetrics,
  createRandom,
  inspectSample,
  gradientNorms,
  makeXorDataset,
  stratifiedSplit,
  trainXor,
  probeRuntime,
};
