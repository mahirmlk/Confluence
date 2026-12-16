"use strict";
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS mirrors the neural engine pattern. */

const tf = require("@tensorflow/tfjs");
const { createRandom } = require("../neural/neural-engine.cjs");

const IMAGE_SIZE = 16;

/**
 * Seeded synthetic segmentation data: same shape generator style as the
 * CNN classification fixture, but each sample carries its exact binary
 * foreground mask (painted pixels) alongside the noisy grayscale input.
 */
function makeSegmentationDataset(sampleCount = 300, seed = 42) {
  if (!Number.isInteger(sampleCount) || sampleCount < 120 || sampleCount > 900) {
    throw new RangeError("Sample count must be between 120 and 900.");
  }
  const random = createRandom(seed);
  const samples = [];
  for (let index = 0; index < sampleCount; index += 1) {
    const label = index % 3;
    const pixels = new Array(IMAGE_SIZE * IMAGE_SIZE).fill(0);
    const mask = new Array(IMAGE_SIZE * IMAGE_SIZE).fill(0);
    const x0 = 2 + Math.floor(random() * 4);
    const y0 = 2 + Math.floor(random() * 4);
    const len = 6 + Math.floor(random() * 5);
    const th = 2 + Math.floor(random() * 2);
    const paint = (r, c) => {
      if (r >= 0 && r < IMAGE_SIZE && c >= 0 && c < IMAGE_SIZE) {
        pixels[r * IMAGE_SIZE + c] = 1;
        mask[r * IMAGE_SIZE + c] = 1;
      }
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
    samples.push({ id: index, label, pixels: noisy, mask });
  }
  for (let i = samples.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [samples[i], samples[j]] = [samples[j], samples[i]];
  }
  return samples;
}

function splitSegmentation(samples, seed) {
  const random = createRandom(seed ^ 0x51ab);
  const byClass = [[], [], []];
  for (const sample of samples) byClass[sample.label].push(sample);
  const train = [];
  const validation = [];
  for (const group of byClass) {
    const shuffled = [...group];
    for (let i = shuffled.length - 1; i > 0; i -= 1) {
      const j = Math.floor(random() * (i + 1));
      [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
    }
    const cut = Math.floor(shuffled.length * 0.7);
    train.push(...shuffled.slice(0, cut));
    validation.push(...shuffled.slice(cut));
  }
  return { train, validation };
}

function toImageTensor(samples, field = "pixels") {
  return tf.tensor4d(samples.map((sample) => {
    const rows = [];
    for (let r = 0; r < IMAGE_SIZE; r += 1) {
      const row = [];
      for (let c = 0; c < IMAGE_SIZE; c += 1) row.push([sample[field][r * IMAGE_SIZE + c]]);
      rows.push(row);
    }
    return rows;
  }));
}

function segmentationMetrics(probabilities, masks) {
  let tp = 0, fp = 0, fn = 0, correct = 0, total = 0;
  probabilities.forEach((probs, i) => {
    probs.forEach((p, k) => {
      const predicted = p >= 0.5 ? 1 : 0;
      const actual = masks[i][k] >= 0.5 ? 1 : 0;
      total += 1;
      if (predicted === actual) correct += 1;
      if (predicted === 1 && actual === 1) tp += 1;
      else if (predicted === 1) fp += 1;
      else if (actual === 1) fn += 1;
    });
  });
  const union = tp + fp + fn;
  return {
    pixelAccuracy: total ? correct / total : 0,
    foregroundIoU: union ? tp / union : 1,
    dice: 2 * tp + fp + fn ? (2 * tp) / (2 * tp + fp + fn) : 1,
    tp, fp, fn,
  };
}

async function predictMasks(model, tensor) {
  const output = model.predict(tensor);
  const values = Array.from(output.dataSync());
  output.dispose();
  const rows = [];
  for (let i = 0; i < values.length; i += IMAGE_SIZE * IMAGE_SIZE) {
    rows.push(Array.from(values.slice(i, i + IMAGE_SIZE * IMAGE_SIZE)));
  }
  return rows;
}

function buildSegmentationModel(filters1, filters2, seed) {
  const model = tf.sequential({ name: "shape-segmentation" });
  model.add(tf.layers.conv2d({
    name: "enc_conv",
    inputShape: [IMAGE_SIZE, IMAGE_SIZE, 1],
    filters: filters1,
    kernelSize: 3,
    padding: "same",
    activation: "relu",
    kernelInitializer: tf.initializers.glorotUniform({ seed }),
  }));
  model.add(tf.layers.maxPooling2d({ name: "pool", poolSize: [2, 2] }));
  model.add(tf.layers.conv2d({
    name: "bottleneck",
    filters: filters2,
    kernelSize: 3,
    padding: "same",
    activation: "relu",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 7919 }),
  }));
  // No upsampling2d layer in this TF.js build; transposed convolution
  // with stride 2 is the decoder upsampling step.
  model.add(tf.layers.conv2dTranspose({
    name: "dec_up",
    filters: filters2,
    kernelSize: 3,
    strides: [2, 2],
    padding: "same",
    activation: "relu",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 15838 }),
  }));
  model.add(tf.layers.conv2d({
    name: "mask_head",
    filters: 1,
    kernelSize: 1,
    padding: "same",
    activation: "sigmoid",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 23757 }),
  }));
  return model;
}

async function trainSegmentation(config, emit = () => {}, shouldCancel = () => false) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new TypeError("Segmentation training configuration must be an object.");
  }
  const sampleCount = config.sampleCount ?? 300;
  const epochs = config.epochs ?? 15;
  const batchSize = config.batchSize ?? 32;
  const learningRate = config.learningRate ?? 0.01;
  const filters1 = config.filters1 ?? 4;
  const filters2 = config.filters2 ?? 8;
  const seed = config.seed ?? 42;
  if (!Number.isInteger(sampleCount) || sampleCount < 120 || sampleCount > 900) throw new RangeError("Sample count must be between 120 and 900.");
  if (!Number.isInteger(epochs) || epochs < 5 || epochs > 80) throw new RangeError("Epochs must be between 5 and 80.");
  if (!Number.isInteger(batchSize) || batchSize < 4 || batchSize > 64) throw new RangeError("Batch size must be between 4 and 64.");
  if (!(learningRate >= 0.001 && learningRate <= 0.1)) throw new RangeError("Learning rate must be between 0.001 and 0.1.");
  if (!Number.isInteger(filters1) || filters1 < 2 || filters1 > 16) throw new RangeError("Encoder filters must be between 2 and 16.");
  if (!Number.isInteger(filters2) || filters2 < 2 || filters2 > 32) throw new RangeError("Bottleneck filters must be between 2 and 32.");
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("Seed must be a 32-bit unsigned integer.");

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeSegmentationDataset(sampleCount, seed);
  const { train, validation } = splitSegmentation(dataset, seed);
  const xTrain = toImageTensor(train);
  const yTrain = toImageTensor(train, "mask");
  const xValidation = toImageTensor(validation);
  const yValidation = toImageTensor(validation, "mask");
  const model = buildSegmentationModel(filters1, filters2, seed);
  const optimizer = tf.train.adam(learningRate);
  model.compile({ optimizer, loss: "binaryCrossentropy" });
  const random = createRandom(seed ^ 0x9e3779b9);
  const history = [];
  emit({
    type: "dataset",
    dataset: dataset.slice(0, 9),
    train_count: train.length,
    validation_count: validation.length,
  });

  try {
    for (let epoch = 0; epoch < epochs; epoch += 1) {
      if (shouldCancel()) throw new Error("Training canceled.");
      const shuffled = [...train];
      for (let i = shuffled.length - 1; i > 0; i -= 1) {
        const j = Math.floor(random() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      for (let start = 0; start < shuffled.length; start += batchSize) {
        if (shouldCancel()) throw new Error("Training canceled.");
        const batch = shuffled.slice(start, Math.min(start + batchSize, shuffled.length));
        const xBatch = toImageTensor(batch);
        const yBatch = toImageTensor(batch, "mask");
        try {
          await model.trainOnBatch(xBatch, yBatch);
        } finally {
          xBatch.dispose();
          yBatch.dispose();
        }
      }
      const trainPred = await predictMasks(model, xTrain);
      const trainMetrics = segmentationMetrics(trainPred, train.map((s) => s.mask));
      const valPred = await predictMasks(model, xValidation);
      const valMetrics = segmentationMetrics(valPred, validation.map((s) => s.mask));
      const bceOf = (preds, samples) => samples.reduce((sum, s, i) =>
        sum + s.mask.reduce((inner, g, k) => {
          const p = Math.min(1 - 1e-7, Math.max(1e-7, preds[i][k]));
          return inner - (g * Math.log(p) + (1 - g) * Math.log(1 - p));
        }, 0) / s.mask.length, 0) / samples.length;
      const snapshot = {
        epoch: epoch + 1,
        train_loss: bceOf(trainPred, train),
        validation_loss: bceOf(valPred, validation),
        train_accuracy: trainMetrics.pixelAccuracy,
        validation_accuracy: valMetrics.pixelAccuracy,
        validation_iou: valMetrics.foregroundIoU,
        validation_dice: valMetrics.dice,
      };
      history.push(snapshot);
      emit({ type: "epoch", snapshot });
      await new Promise((resolve) => setTimeout(resolve, 0));
    }

    const finalPred = await predictMasks(model, xValidation);
    const finalMetrics = segmentationMetrics(finalPred, validation.map((s) => s.mask));
    const selectedIndex = 0;
    const selected = validation[selectedIndex];
    const predictedFlat = finalPred[selectedIndex];
    const predictedMask = [];
    const predictedProbabilities = [];
    for (let r = 0; r < IMAGE_SIZE; r += 1) {
      const maskRow = [];
      const probRow = [];
      for (let c = 0; c < IMAGE_SIZE; c += 1) {
        const p = predictedFlat[r * IMAGE_SIZE + c];
        probRow.push(p);
        maskRow.push(p >= 0.5 ? 1 : 0);
      }
      predictedMask.push(maskRow);
      predictedProbabilities.push(probRow);
    }

    return {
      dataset: dataset.slice(0, 9),
      train_count: train.length,
      validation_count: validation.length,
      history,
      final_metrics: finalMetrics,
      parameterCount: model.countParams(),
      architecture: `conv${filters1}(3×3) → pool2 → conv${filters2}(3×3) → deconv${filters2}(3×3,s2) → conv1(1×1,sigmoid)`,
      selected_sample: selected,
      predicted_mask: predictedMask,
      predicted_probabilities: predictedProbabilities,
      runtime: {
        tensorflowjs_version: tf.version.tfjs,
        backend: tf.getBackend(),
        seed,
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
  IMAGE_SIZE,
  buildSegmentationModel,
  makeSegmentationDataset,
  segmentationMetrics,
  trainSegmentation,
};
