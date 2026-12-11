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
const { engine: engineSingleton } = require("@tensorflow/tfjs-core");

const OPTIMIZERS = Object.freeze(["sgd", "momentum", "rmsprop", "adam", "adamw"]);
const ADAMW_WEIGHT_DECAY = 0.01;

/**
 * AdamW for TensorFlow.js core, which ships no AdamW optimizer.
 * Decoupled weight decay: p -= lr * wd * p, applied separately from the
 * adaptive gradient step (Loshchilov & Hutter). Moment tensors are kept
 * alive with tf.keep so they survive the engine's scoped training step,
 * and variables are resolved through the engine registry by name (the
 * same mechanism the built-in SGD optimizer uses).
 */
class AdamWOptimizer extends tf.Optimizer {
  constructor(learningRate, weightDecay = ADAMW_WEIGHT_DECAY) {
    super();
    this.learningRate = learningRate;
    this.weightDecay = weightDecay;
    this.beta1 = 0.9;
    this.beta2 = 0.999;
    this.epsilon = 1e-8;
    this.t = 0;
    this.m = new Map();
    this.v = new Map();
  }

  applyGradients(variableGradients) {
    this.t += 1;
    const entries = Array.isArray(variableGradients)
      ? variableGradients.map((entry) => ({ name: entry.name, gradient: entry.tensor }))
      : Object.keys(variableGradients).map((name) => ({ name, gradient: variableGradients[name] }));
    const registered = engineSingleton().registeredVariables;
    for (const { name, gradient } of entries) {
      if (gradient == null) continue;
      const value = registered[name];
      if (!value) continue;
      if (!this.m.has(name)) {
        this.m.set(name, tf.keep(tf.zerosLike(value)));
        this.v.set(name, tf.keep(tf.zerosLike(value)));
      }
      const m = this.m.get(name);
      const v = this.v.get(name);
      const mNew = tf.keep(tf.tidy(() => m.mul(this.beta1).add(gradient.mul(1 - this.beta1))));
      const vNew = tf.keep(tf.tidy(() => v.mul(this.beta2).add(gradient.square().mul(1 - this.beta2))));
      this.m.set(name, mNew);
      this.v.set(name, vNew);
      const biasCorrection1 = 1 - this.beta1 ** this.t;
      const biasCorrection2 = 1 - this.beta2 ** this.t;
      tf.tidy(() => {
        const update = mNew.div(biasCorrection1)
          .div(vNew.div(biasCorrection2).sqrt().add(this.epsilon))
          .mul(this.learningRate);
        const decayed = value.mul(1 - this.learningRate * this.weightDecay);
        value.assign(decayed.sub(update));
      });
      m.dispose();
      v.dispose();
    }
    this.incrementIterations();
  }

  dispose() {
    this.m.forEach((tensor) => tensor.dispose());
    this.v.forEach((tensor) => tensor.dispose());
    this.m.clear();
    this.v.clear();
    try {
      super.dispose();
    } catch {
      // Base dispose is optional across TF.js builds; moments already freed.
    }
  }
}

function createOptimizer(name, learningRate) {
  switch (name) {
    case "sgd": return tf.train.sgd(learningRate);
    case "momentum": {
      const momentum = tf.train.momentum(learningRate, 0.9);
      // TF.js momentum accumulators are not freed by its dispose(); wrap it
      // so race/training runs return the tensor count to baseline (tested).
      const originalDispose = momentum.dispose.bind(momentum);
      momentum.dispose = () => {
        try {
          momentum.accumulations?.forEach((entry) => {
            const tensor = entry?.variable ?? entry?.tensor ?? entry;
            tensor?.dispose?.();
          });
          // TF.js momentum also keeps private m and c scalar tensors its
          // dispose() does not free (verified by tensor-count tests).
          if (momentum.m && typeof momentum.m.dispose === "function") momentum.m.dispose();
          if (momentum.c && typeof momentum.c.dispose === "function") momentum.c.dispose();
        } catch {
          // Accumulator shape is implementation-private; never mask training errors.
        }
        originalDispose();
      };
      return momentum;
    }
    case "rmsprop": return tf.train.rmsprop(learningRate);
    case "adam": return tf.train.adam(learningRate);
    case "adamw": return new AdamWOptimizer(learningRate, ADAMW_WEIGHT_DECAY);
    default: throw new RangeError(`Unknown optimizer "${String(name)}". Expected one of: ${OPTIMIZERS.join(", ")}.`);
  }
}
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
  if (!OPTIMIZERS.includes(config.optimizer)) throw new RangeError(`Unknown optimizer "${String(config.optimizer)}". Expected one of: ${OPTIMIZERS.join(", ")}.`);

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeXorDataset(config.sampleCount ?? 160, config.seed);
  const { train, validation } = stratifiedSplit(dataset, config.seed);
  const xTrain = tf.tensor2d(train.map((sample) => [sample.x, sample.y]));
  const yTrain = tf.tensor2d(train.map((sample) => [sample.label]));
  const xValidation = tf.tensor2d(validation.map((sample) => [sample.x, sample.y]));
  const yValidation = tf.tensor2d(validation.map((sample) => [sample.label]));
  const { model } = buildModel(config.layers, config.seed);
  const optimizer = createOptimizer(config.optimizer, config.learningRate);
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

async function trainOptimizerRace(config, emit = () => {}, shouldCancel = () => false) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new TypeError("Optimizer race configuration must be an object.");
  }
  const summary = assertValidArchitecture(config.layers, 2);
  const { optimizers } = config;
  if (!Array.isArray(optimizers) || optimizers.length < 2 || optimizers.length > OPTIMIZERS.length
    || optimizers.some((name) => !OPTIMIZERS.includes(name))
    || new Set(optimizers).size !== optimizers.length) {
    throw new RangeError(`Race needs 2 to ${OPTIMIZERS.length} distinct optimizers from: ${OPTIMIZERS.join(", ")}.`);
  }
  await tf.setBackend("cpu");
  await tf.ready();

  const results = [];
  let trainCount = 0;
  let validationCount = 0;
  for (const optimizerName of optimizers) {
    if (shouldCancel()) throw new Error("Training canceled.");
    emit({ type: "optimizer-start", optimizer: optimizerName });
    const metricsHistory = [];
    let diverged = false;
    let result = null;
    try {
      result = await trainBuiltArchitecture(
        { ...config, optimizer: optimizerName },
        (event) => {
          if (event.type === "dataset") {
            trainCount = event.train_count;
            validationCount = event.validation_count;
          } else if (event.type === "epoch") {
            const snapshot = event.snapshot;
            const finite = Number.isFinite(snapshot.validation_loss) && Number.isFinite(snapshot.train_loss);
            if (!finite) diverged = true;
            metricsHistory.push({
              epoch: snapshot.epoch,
              train_loss: snapshot.train_loss,
              validation_loss: snapshot.validation_loss,
              train_accuracy: snapshot.train_accuracy,
              validation_accuracy: snapshot.validation_accuracy,
            });
            emit({ type: "optimizer-epoch", optimizer: optimizerName, snapshot: metricsHistory.at(-1), diverged });
          }
        },
        () => shouldCancel() || diverged,
      );
    } catch (error) {
      if (shouldCancel()) throw error;
      if (!diverged) throw error;
      // Divergence stop: keep partial history and continue the race.
    }
    const final = !diverged && result ? metricsHistory.at(-1) ?? null : null;
    const entry = {
      optimizer: optimizerName,
      diverged,
      stepsExecuted: metricsHistory.length,
      history: metricsHistory,
      final,
    };
    results.push(entry);
    emit({ type: "optimizer-done", optimizer: optimizerName, entry });
  }

  let winner = null;
  let winningLoss = Infinity;
  for (const entry of results) {
    if (!entry.diverged && entry.final && entry.final.validation_loss < winningLoss) {
      winningLoss = entry.final.validation_loss;
      winner = entry.optimizer;
    }
  }

  return {
    results,
    winner,
    winningValidationLoss: winner ? winningLoss : null,
    architecture: summary,
    train_count: trainCount,
    validation_count: validationCount,
    runtime: {
      tensorflowjs_version: tf.version.tfjs,
      backend: tf.getBackend(),
      seed: config.seed,
    },
  };
}

module.exports = {
  OPTIMIZERS,
  AdamWOptimizer,
  buildModel,
  collectWeights,
  createOptimizer,
  trainBuiltArchitecture,
  trainOptimizerRace,
};
