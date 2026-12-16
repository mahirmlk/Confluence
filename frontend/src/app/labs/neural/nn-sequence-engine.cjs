"use strict";
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS mirrors the neural engine pattern. */

const tf = require("@tensorflow/tfjs");
const {
  binaryMetrics,
  createRandom,
  stratifiedSplit,
} = require("./neural-engine.cjs");

const CELL_TYPES = Object.freeze(["simpleRNN", "lstm", "gru"]);

/**
 * Seeded first-token-recall task: each sequence is T values in {-1, +1}
 * and the label is whether the FIRST token is +1. Solving it requires
 * carrying information across timesteps in the recurrent state, which is
 * exactly what this lesson visualizes (hidden states + input gradients).
 */
function makeSequenceDataset(sampleCount = 256, sequenceLength = 8, seed = 42) {
  if (!Number.isInteger(sampleCount) || sampleCount < 40 || sampleCount > 512) {
    throw new RangeError("Sequence sample count must be between 40 and 512.");
  }
  if (!Number.isInteger(sequenceLength) || sequenceLength < 3 || sequenceLength > 16) {
    throw new RangeError("Sequence length must be between 3 and 16.");
  }
  const random = createRandom(seed);
  const samples = Array.from({ length: sampleCount }, (_, index) => {
    const sequence = Array.from({ length: sequenceLength }, () => (random() < 0.5 ? -1 : 1));
    return { id: index, sequence, label: sequence[0] > 0 ? 1 : 0 };
  });
  for (let i = samples.length - 1; i > 0; i--) {
    const j = Math.floor(random() * (i + 1));
    [samples[i], samples[j]] = [samples[j], samples[i]];
  }
  return samples;
}

function collectWeights(model) {
  return model.layers.map((layer) => ({
    name: layer.name,
    weights: layer.getWeights().map((tensor) => ({
      shape: [...tensor.shape],
      values: Array.from(tensor.dataSync()),
    })),
  }));
}

function buildSequenceModel(cellType, units, seed) {
  const model = tf.sequential({ name: `sequence-${cellType}` });
  const shared = {
    name: "recurrent",
    units,
    kernelInitializer: tf.initializers.glorotUniform({ seed }),
    biasInitializer: "zeros",
  };
  if (cellType === "simpleRNN") {
    model.add(tf.layers.simpleRNN({
      ...shared,
      inputShape: [null, 1],
      activation: "tanh",
      returnSequences: false,
    }));
  } else if (cellType === "lstm") {
    model.add(tf.layers.lstm({
      ...shared,
      inputShape: [null, 1],
      activation: "tanh",
      recurrentActivation: "sigmoid",
      returnSequences: false,
    }));
  } else if (cellType === "gru") {
    // GRU (Cho et al. 2014): update/reset gates, no separate cell state.
    // Manual unroll is not exposed for gated cells (hidden_states stays
    // null, same honest treatment as LSTM); BPTT input gradients remain.
    model.add(tf.layers.gru({
      ...shared,
      inputShape: [null, 1],
      activation: "tanh",
      recurrentActivation: "sigmoid",
      returnSequences: false,
    }));
  } else {
    throw new RangeError(`Unknown cell type "${String(cellType)}". Expected one of: ${CELL_TYPES.join(", ")}.`);
  }
  model.add(tf.layers.dense({
    name: "output_sigmoid",
    units: 1,
    activation: "sigmoid",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 7919 }),
    biasInitializer: "zeros",
  }));
  return model;
}

/** Manual simple-RNN unroll from collected weights; verifies against the TF model in tests. */
function unrollSimpleRnn(weights, sequence) {
  const recurrentLayer = weights[0];
  const outputLayer = weights[1];
  const kernel = recurrentLayer.weights[0].values; // [1, units]
  const recurrentKernel = recurrentLayer.weights[1].values; // [units, units], row-major [prev, next]
  const bias = recurrentLayer.weights[2].values;
  const units = bias.length;
  let hidden = new Array(units).fill(0);
  const states = [];
  for (const value of sequence) {
    const next = new Array(units);
    for (let j = 0; j < units; j += 1) {
      let sum = value * kernel[j] + bias[j];
      for (let i = 0; i < units; i += 1) sum += hidden[i] * recurrentKernel[i * units + j];
      next[j] = Math.tanh(sum);
    }
    hidden = next;
    states.push([...hidden]);
  }
  const outputKernel = outputLayer.weights[0].values;
  const outputBias = outputLayer.weights[1].values[0];
  let logit = outputBias;
  for (let j = 0; j < units; j += 1) logit += hidden[j] * outputKernel[j];
  return {
    states,
    logit,
    probability: 1 / (1 + Math.exp(-logit)),
  };
}

function inputGradientNorms(model, sample) {
  // The backing tensor must be disposed separately from its variable
  // wrapper or each call leaks one tensor (verified by tensor counts).
  const data = tf.tensor3d([sample.sequence.map((value) => [value])]);
  const input = tf.variable(data);
  const target = tf.tensor2d([[sample.label]]);
  try {
    return tf.tidy(() => {
      const { grads } = tf.variableGrads(() => {
        const output = model.predict(input);
        return tf.losses.logLoss(target, output).mean();
      }, [input]);
      const gradient = grads[input.name];
      return gradient ? Array.from(gradient.dataSync()).map((value) => Math.abs(value)) : [];
    });
  } finally {
    input.dispose();
    data.dispose();
    target.dispose();
  }
}

async function trainSequence(config, emit = () => {}, shouldCancel = () => false) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new TypeError("Sequence training configuration must be an object.");
  }
  if (!CELL_TYPES.includes(config.cellType)) {
    throw new RangeError(`Unknown cell type "${String(config.cellType)}". Expected one of: ${CELL_TYPES.join(", ")}.`);
  }
  if (!Number.isInteger(config.units) || config.units < 2 || config.units > 32) {
    throw new RangeError("Hidden units must be between 2 and 32.");
  }
  if (!Number.isInteger(config.epochs) || config.epochs < 10 || config.epochs > 200) {
    throw new RangeError("Epochs must be between 10 and 200.");
  }
  if (!Number.isInteger(config.batchSize) || config.batchSize < 4 || config.batchSize > 64) {
    throw new RangeError("Batch size must be between 4 and 64.");
  }
  if (!(config.learningRate >= 0.001 && config.learningRate <= 0.3)) {
    throw new RangeError("Learning rate must be between 0.001 and 0.3.");
  }
  const sequenceLength = config.sequenceLength ?? 8;
  const sampleCount = config.sampleCount ?? 256;

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeSequenceDataset(sampleCount, sequenceLength, config.seed);
  const { train, validation } = stratifiedSplit(dataset, config.seed);
  const toTensor = (rows) => tf.tensor3d(rows.map((sample) => sample.sequence.map((value) => [value])));
  const xTrain = toTensor(train);
  const yTrain = tf.tensor2d(train.map((sample) => [sample.label]));
  const xValidation = toTensor(validation);
  const yValidation = tf.tensor2d(validation.map((sample) => [sample.label]));
  const model = buildSequenceModel(config.cellType, config.units, config.seed);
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
        const xBatch = toTensor(batch);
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
      };
      history.push(snapshot);
      emit({ type: "epoch", snapshot });
      await new Promise((resolve) => setTimeout(resolve, 0));
    }

    const selected = validation[0] ?? train[0];
    const finalWeights = collectWeights(model);
    const selectedInput = tf.tensor3d([selected.sequence.map((value) => [value])]);
    const selectedOutput = model.predict(selectedInput);
    const selectedProbability = (await selectedOutput.data())[0];
    selectedInput.dispose();
    selectedOutput.dispose();

    const manual = config.cellType === "simpleRNN" ? unrollSimpleRnn(finalWeights, selected.sequence) : null;

    return {
      dataset,
      train_count: train.length,
      validation_count: validation.length,
      history,
      weights: finalWeights,
      selected_sample: selected,
      selected_probability: selectedProbability,
      manual_probability: manual ? manual.probability : null,
      hidden_states: manual ? manual.states : null,
      input_gradient_norms: inputGradientNorms(model, selected),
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
  CELL_TYPES,
  buildSequenceModel,
  collectWeights,
  inputGradientNorms,
  makeSequenceDataset,
  trainSequence,
  unrollSimpleRnn,
};
