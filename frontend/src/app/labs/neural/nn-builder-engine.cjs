"use strict";
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS mirrors the neural engine pattern. */

const tf = require("@tensorflow/tfjs");
const {
  binaryMetrics,
  createRandom,
  gradientNorms,
  inspectSample,
  makeXorDataset,
  stratifiedSplit,
} = require("./neural-engine.cjs");
const { assertValidArchitecture } = require("./nn-builder-spec.cjs");

function collectWeights(model) {
  return model.layers.map((layer) => ({
    name: layer.name,
    weights: layer.getWeights().map((tensor) => ({
      shape: [...tensor.shape],
      values: Array.from(tensor.dataSync()),
    })),
  }));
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

function buildModel(layers, seed) {
  const summary = assertValidArchitecture(layers, 2);
  const model = tf.sequential({ name: "builder-mlp" });
  layers.forEach((layer, index) => {
    model.add(tf.layers.dense({
      name: `hidden_${index + 1}`,
      ...(index === 0 ? { inputShape: [2] } : {}),
      units: layer.units,
      activation: layer.activation,
      kernelInitializer: tf.initializers.glorotUniform({ seed: seed + index * 7919 }),
      biasInitializer: "zeros",
    }));
    const dropout = layer.dropout ?? 0;
    if (dropout > 0) {
      model.add(tf.layers.dropout({ name: `dropout_${index + 1}`, rate: dropout, seed: seed + 104729 + index }));
    }
  });
  model.add(tf.layers.dense({
    name: "output_sigmoid",
    units: 1,
    activation: "sigmoid",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 1299709 }),
    biasInitializer: "zeros",
  }));
  return { model, summary };
}

async function trainBuiltArchitecture(config, emit = () => {}, shouldCancel = () => false) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new TypeError("Builder training configuration must be an object.");
  }
  const summary = assertValidArchitecture(config.layers, 2);
  if (config.epochs < 10 || config.epochs > 200) throw new RangeError("Epochs must be between 10 and 200.");
  if (config.batchSize < 4 || config.batchSize > 64) throw new RangeError("Batch size must be between 4 and 64.");
  if (!(config.learningRate >= 0.001 && config.learningRate <= 0.3)) throw new RangeError("Learning rate must be between 0.001 and 0.3.");
  if (config.optimizer !== "adam" && config.optimizer !== "sgd") throw new RangeError("Choose Adam or SGD.");

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeXorDataset(config.sampleCount ?? 160, config.seed);
  const { train, validation } = stratifiedSplit(dataset, config.seed);
  const xTrain = tf.tensor2d(train.map((sample) => [sample.x, sample.y]));
  const yTrain = tf.tensor2d(train.map((sample) => [sample.label]));
  const xValidation = tf.tensor2d(validation.map((sample) => [sample.x, sample.y]));
  const yValidation = tf.tensor2d(validation.map((sample) => [sample.label]));
  const { model } = buildModel(config.layers, config.seed);
  const optimizer = config.optimizer === "sgd"
    ? tf.train.sgd(config.learningRate)
    : tf.train.adam(config.learningRate);
  model.compile({ optimizer, loss: "binaryCrossentropy" });
  const random = createRandom(config.seed ^ 0xa511e9b3);
  const history = [];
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
      for (let start = 0; start < shuffled.length; start += config.batchSize) {
        if (shouldCancel()) throw new Error("Training canceled.");
        const batch = shuffled.slice(start, Math.min(start + config.batchSize, shuffled.length));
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
      const snapshot = {
        epoch: epoch + 1,
        train_loss: trainMetrics.loss,
        validation_loss: validationMetrics.loss,
        train_accuracy: trainMetrics.accuracy,
        validation_accuracy: validationMetrics.accuracy,
        weights: collectWeights(model),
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
    const singleTanhNoDropout = config.layers.length === 1
      && config.layers[0].activation === "tanh"
      && (config.layers[0].dropout ?? 0) === 0;
    return {
      dataset,
      train_count: train.length,
      validation_count: validation.length,
      history,
      weights: finalWeights,
      architecture: summary,
      layers: config.layers,
      selected_sample: selected,
      selected_forward: singleTanhNoDropout ? inspectSample(finalWeights, selected) : null,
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

module.exports = {
  buildModel,
  collectWeights,
  trainBuiltArchitecture,
};
