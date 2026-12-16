"use strict";
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS mirrors the neural engine pattern. */

const tf = require("@tensorflow/tfjs");
const { createRandom } = require("../neural/neural-engine.cjs");

const IMAGE_SIZE = 16;
const CLASS_NAMES = Object.freeze(["horizontal bar", "vertical bar", "plus"]);

/**
 * Seeded synthetic shape dataset: 16×16 grayscale images of a jittered
 * horizontal bar (class 0), vertical bar (class 1), or plus (class 2).
 * Deterministic per seed; classes balanced by construction.
 */
function makeShapeDataset(sampleCount = 300, seed = 42) {
  if (!Number.isInteger(sampleCount) || sampleCount < 120 || sampleCount > 900) {
    throw new RangeError("Sample count must be between 120 and 900.");
  }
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
    samples.push({ id: index, label, pixels: noisy });
  }
  // Seeded shuffle keeps class balance (index % 3 construction) approximately stratified after split-by-position below.
  for (let i = samples.length - 1; i > 0; i -= 1) {
    const j = Math.floor(random() * (i + 1));
    [samples[i], samples[j]] = [samples[j], samples[i]];
  }
  return samples;
}

function stratifiedShapeSplit(samples, seed) {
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

function toImageTensor(samples) {
  return tf.tensor4d(samples.map((sample) => {
    const rows = [];
    for (let r = 0; r < IMAGE_SIZE; r += 1) {
      const row = [];
      for (let c = 0; c < IMAGE_SIZE; c += 1) row.push([sample.pixels[r * IMAGE_SIZE + c]]);
      rows.push(row);
    }
    return rows;
  }));
}

function toLabelTensor(samples) {
  return tf.tensor2d(samples.map((sample) => {
    const row = [0, 0, 0];
    row[sample.label] = 1;
    return row;
  }));
}

function multiclassMetrics(probabilities, labels) {
  let correct = 0;
  const confusion = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  let loss = 0;
  probabilities.forEach((probs, i) => {
    const predicted = probs.indexOf(Math.max(...probs));
    confusion[labels[i]][predicted] += 1;
    if (predicted === labels[i]) correct += 1;
    loss += -Math.log(Math.max(probs[labels[i]], 1e-12));
  });
  return { accuracy: correct / Math.max(1, labels.length), loss: loss / Math.max(1, labels.length), confusion };
}

async function predictRows(model, tensor) {
  const output = model.predict(tensor);
  const values = Array.from(output.dataSync());
  output.dispose();
  const rows = [];
  for (let i = 0; i < values.length; i += 3) rows.push([values[i], values[i + 1], values[i + 2]]);
  return rows;
}

function buildCnn(filters1, filters2, seed) {
  const model = tf.sequential({ name: "shape-cnn" });
  model.add(tf.layers.conv2d({
    name: "conv1",
    inputShape: [IMAGE_SIZE, IMAGE_SIZE, 1],
    filters: filters1,
    kernelSize: 3,
    padding: "same",
    activation: "relu",
    kernelInitializer: tf.initializers.glorotUniform({ seed }),
  }));
  model.add(tf.layers.maxPooling2d({ name: "pool1", poolSize: [2, 2] }));
  model.add(tf.layers.conv2d({
    name: "conv2",
    filters: filters2,
    kernelSize: 3,
    padding: "same",
    activation: "relu",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 7919 }),
  }));
  model.add(tf.layers.flatten({ name: "flatten" }));
  model.add(tf.layers.dense({
    name: "classifier",
    units: 3,
    activation: "softmax",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 15838 }),
  }));
  return model;
}

/** Occlusion sensitivity: true-class probability drop when each 4×4 patch (stride 4) is zeroed. */
async function occlusionDrops(model, sample) {
  const baseTensor = toImageTensor([sample]);
  const baseProbs = (await predictRows(model, baseTensor))[0];
  const drops = [];
  for (let top = 0; top < IMAGE_SIZE; top += 4) {
    const row = [];
    for (let left = 0; left < IMAGE_SIZE; left += 4) {
      const occluded = { ...sample, pixels: [...sample.pixels] };
      for (let r = top; r < top + 4; r += 1) {
        for (let c = left; c < left + 4; c += 1) occluded.pixels[r * IMAGE_SIZE + c] = 0;
      }
      const tensor = toImageTensor([occluded]);
      const probs = (await predictRows(model, tensor))[0];
      tensor.dispose();
      row.push(Math.max(-1, Math.min(1, baseProbs[sample.label] - probs[sample.label])));
    }
    drops.push(row);
  }
  baseTensor.dispose();
  return { baseProbabilities: baseProbs, drops };
}

/**
 * Localization map for this architecture. Classic Grad-CAM GAP-pools
 * gradients into per-channel weights, which assumes a global-average-pool
 * head; this CNN instead flattens into a dense head, where GAP weights
 * cancel across positions (verified: channel means are mostly negative
 * while per-position kernel weights vary in sign). The exact analogue
 * here is the logit contribution map: heat[r,c] = relu(Σ_f A[r,c,f] ·
 * W[flat(r,c,f), class]) — gradient×activation equals the exact additive
 * decomposition of the class logit (finite-difference verified in probe).
 * Labeled as a contribution map, not textbook Grad-CAM, in the UI.
 */
function computeGradCam(model, sample) {
  const input = toImageTensor([sample]);
  const conv1Out = model.layers[0].apply(input, { training: false });
  const pooled = model.layers[1].apply(conv1Out, { training: false });
  const conv2Out = model.layers[2].apply(pooled, { training: false });
  const filters = conv2Out.shape[3];
  const rows = conv2Out.shape[1];
  const cols = conv2Out.shape[2];
  try {
    const probs = tf.tidy(() => Array.from(model.layers[4].apply(model.layers[3].apply(conv2Out, { training: false }), { training: false }).dataSync()));
    const classIndex = probs.indexOf(Math.max(...probs));
    const [kernel] = model.layers[4].getWeights();
    const kernelValues = Array.from(kernel.dataSync());
    const activationValues = Array.from(conv2Out.dataSync());
    const heatRaw = [];
    let max = 0;
    const channelTotals = Array(filters).fill(0);
    for (let r = 0; r < rows; r += 1) {
      const row = [];
      for (let c = 0; c < cols; c += 1) {
        let v = 0;
        for (let f = 0; f < filters; f += 1) {
          const flatIndex = ((r * cols) + c) * filters + f;
          const contribution = activationValues[flatIndex] * kernelValues[flatIndex * 3 + classIndex];
          v += contribution;
          channelTotals[f] += contribution;
        }
        const relu = Math.max(0, v);
        row.push(relu);
        if (relu > max) max = relu;
      }
      heatRaw.push(row);
    }
    const heatmap = heatRaw.map((row) => row.map((v) => (max > 0 ? v / max : 0)));
    return { heatmap, classIndex, classProbability: probs[classIndex], channelContributions: channelTotals };
  } finally {
    conv2Out.dispose();
    pooled.dispose();
    conv1Out.dispose();
    input.dispose();
  }
}

async function trainCnn(config, emit = () => {}, shouldCancel = () => false) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new TypeError("CNN training configuration must be an object.");
  }
  const sampleCount = config.sampleCount ?? 300;
  const epochs = config.epochs ?? 25;
  const batchSize = config.batchSize ?? 32;
  const learningRate = config.learningRate ?? 0.01;
  const filters1 = config.filters1 ?? 4;
  const filters2 = config.filters2 ?? 8;
  const seed = config.seed ?? 42;
  if (!Number.isInteger(sampleCount) || sampleCount < 120 || sampleCount > 900) throw new RangeError("Sample count must be between 120 and 900.");
  if (!Number.isInteger(epochs) || epochs < 5 || epochs > 80) throw new RangeError("Epochs must be between 5 and 80.");
  if (!Number.isInteger(batchSize) || batchSize < 4 || batchSize > 64) throw new RangeError("Batch size must be between 4 and 64.");
  if (!(learningRate >= 0.001 && learningRate <= 0.1)) throw new RangeError("Learning rate must be between 0.001 and 0.1.");
  if (!Number.isInteger(filters1) || filters1 < 2 || filters1 > 16) throw new RangeError("Conv1 filters must be between 2 and 16.");
  if (!Number.isInteger(filters2) || filters2 < 2 || filters2 > 32) throw new RangeError("Conv2 filters must be between 2 and 32.");
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("Seed must be a 32-bit unsigned integer.");

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeShapeDataset(sampleCount, seed);
  const { train, validation } = stratifiedShapeSplit(dataset, seed);
  const xTrain = toImageTensor(train);
  const yTrain = toLabelTensor(train);
  const xValidation = toImageTensor(validation);
  const yValidation = toLabelTensor(validation);
  const model = buildCnn(filters1, filters2, seed);
  const optimizer = tf.train.adam(learningRate);
  model.compile({ optimizer, loss: "categoricalCrossentropy" });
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
        const yBatch = toLabelTensor(batch);
        try {
          await model.trainOnBatch(xBatch, yBatch);
        } finally {
          xBatch.dispose();
          yBatch.dispose();
        }
      }
      const trainMetrics = multiclassMetrics(await predictRows(model, xTrain), train.map((s) => s.label));
      const validationMetrics = multiclassMetrics(await predictRows(model, xValidation), validation.map((s) => s.label));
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

    const finalMetrics = multiclassMetrics(await predictRows(model, xValidation), validation.map((s) => s.label));
    // Least-confident among the first 12 validation samples: occlusion on a
    // p=1.00 sample shows ~zero drops and teaches nothing.
    const probeTensor = toImageTensor(validation.slice(0, 12));
    const probeProbs = await predictRows(model, probeTensor);
    probeTensor.dispose();
    let selected = validation[0];
    let selectedProb = probeProbs[0][selected.label];
    probeProbs.forEach((probs, i) => {
      const p = probs[validation[i].label];
      if (p < selectedProb) { selectedProb = p; selected = validation[i]; }
    });
    // Feature maps from the trained conv1 layer, applied directly: a
    // sub-model sharing layers double-disposes on parent teardown.
    const selectedTensor = toImageTensor([selected]);
    const featureOutput = model.layers[0].apply(selectedTensor, { training: false });
    const featureValues = Array.from(featureOutput.dataSync());
    featureOutput.dispose();
    selectedTensor.dispose();
    const featureMaps = [];
    for (let f = 0; f < filters1; f += 1) {
      const map = [];
      for (let r = 0; r < IMAGE_SIZE; r += 1) {
        const row = [];
        for (let c = 0; c < IMAGE_SIZE; c += 1) row.push(featureValues[(r * IMAGE_SIZE + c) * filters1 + f]);
        map.push(row);
      }
      featureMaps.push(map);
    }
    const occlusion = await occlusionDrops(model, selected);
    const gradcam = computeGradCam(model, selected);

    return {
      dataset: dataset.slice(0, 9),
      train_count: train.length,
      validation_count: validation.length,
      history,
      confusion: finalMetrics.confusion,
      final_accuracy: finalMetrics.accuracy,
      parameterCount: model.countParams(),
      architecture: `conv${filters1}(3×3,relu) → maxpool2 → conv${filters2}(3×3,relu) → flatten → dense(3,softmax)`,
      selected_sample: selected,
      feature_maps: featureMaps,
      occlusion,
      gradcam,
      class_names: [...CLASS_NAMES],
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

/**
 * GAP-head twin of buildCnn: identical conv trunk, but global average
 * pooling feeds the classifier instead of flatten. This is the
 * textbook Grad-CAM setting: with a GAP head the gradient of a class
 * logit w.r.t. each feature-map cell is constant across positions,
 * so the Grad-CAM channel weights alpha_k reduce exactly to the
 * classifier weights W[k, class] / (H*W) — verified in tests against
 * real backpropagated gradients.
 */
function buildGapCnn(filters1, filters2, seed) {
  const model = tf.sequential({ name: "shape-gap-cnn" });
  model.add(tf.layers.conv2d({
    name: "gap-conv1",
    inputShape: [IMAGE_SIZE, IMAGE_SIZE, 1],
    filters: filters1,
    kernelSize: 3,
    padding: "same",
    activation: "relu",
    kernelInitializer: tf.initializers.glorotUniform({ seed }),
  }));
  model.add(tf.layers.maxPooling2d({ name: "gap-pool1", poolSize: [2, 2] }));
  model.add(tf.layers.conv2d({
    name: "gap-conv2",
    filters: filters2,
    kernelSize: 3,
    padding: "same",
    activation: "relu",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 7919 }),
  }));
  model.add(tf.layers.globalAveragePooling2d({ name: "gap" }));
  model.add(tf.layers.dense({
    name: "gap-classifier",
    units: 3,
    activation: "softmax",
    kernelInitializer: tf.initializers.glorotUniform({ seed: seed + 15838 }),
  }));
  return model;
}

function gapArchitecture(filters1, filters2) {
  return `conv${filters1}(3×3,relu) → maxpool2 → conv${filters2}(3×3,relu) → global-average-pool → dense(3,softmax)`;
}

/**
 * Textbook Grad-CAM for a GAP-head model: alpha_k = GAP(∂y^target/∂A^k)
 * computed by real backpropagation (tf.grad) to the conv2 feature
 * maps, heat = relu(Σ α_k A^k), normalized and nearest-upsampled to
 * the input resolution. Also returns the classifier weight column so
 * callers can verify the GAP identity alpha_k = W[k,target]/(H·W).
 * The returned model is NOT disposed here (caller owns it).
 */
function computeTextbookGradCam(model, sample, targetClass) {
  const input = toImageTensor([sample]);
  const conv1Out = model.layers[0].apply(input, { training: false });
  const pooled = model.layers[1].apply(conv1Out, { training: false });
  const features = model.layers[2].apply(pooled, { training: false }); // [1,H,W,F]
  const rows = features.shape[1];
  const cols = features.shape[2];
  const filters = features.shape[3];
  const gapLayer = model.layers.find((layer) => layer.name === "gap");
  const classifier = model.layers[model.layers.length - 1];
  let squeezed = null;
  let grads = null;
  try {
    const probs = tf.tidy(() => Array.from(
      classifier.apply(gapLayer.apply(features, { training: false }), { training: false }).dataSync(),
    ));
    const predictedClass = probs.indexOf(Math.max(...probs));
    const target = Number.isInteger(targetClass) && targetClass >= 0 && targetClass < 3
      ? targetClass
      : predictedClass;
    const [kernel, bias] = classifier.getWeights();
    squeezed = features.squeeze([0]);
    const gradFn = tf.grad((a) => {
      // 2-D shapes throughout: TF.js's 1-D matmul backward reshapes
      // gradients into a NaN-dimension tensor in this build.
      const pooledVec = tf.mean(a, [0, 1]).reshape([1, -1]);
      const logits = pooledVec.matMul(kernel).add(bias);
      return logits.reshape([3]).gather(target);
    });
    grads = gradFn(squeezed);
    const alphas = Array.from(tf.mean(grads, [0, 1]).dataSync());
    const kernelValues = Array.from(kernel.dataSync());
    const classifierWeights = Array.from({ length: filters }, (_, f) => kernelValues[f * 3 + target]);
    const activationValues = Array.from(features.dataSync());
    const lowRes = [];
    let max = 0;
    for (let r = 0; r < rows; r += 1) {
      const row = [];
      for (let c = 0; c < cols; c += 1) {
        let v = 0;
        for (let f = 0; f < filters; f += 1) {
          v += alphas[f] * activationValues[((r * cols) + c) * filters + f];
        }
        const relu = Math.max(0, v);
        row.push(relu);
        if (relu > max) max = relu;
      }
      lowRes.push(row);
    }
    const normalizedLowRes = lowRes.map((row) => row.map((v) => (max > 0 ? v / max : 0)));
    const heatmap = [];
    for (let y = 0; y < IMAGE_SIZE; y += 1) {
      const sourceRow = normalizedLowRes[Math.min(rows - 1, Math.floor((y * rows) / IMAGE_SIZE))];
      const outRow = [];
      for (let x = 0; x < IMAGE_SIZE; x += 1) {
        outRow.push(sourceRow[Math.min(cols - 1, Math.floor((x * cols) / IMAGE_SIZE))]);
      }
      heatmap.push(outRow);
    }
    // Per-channel conv2 activations (rounded for transport) so the UI
    // can recompute the weighted sum honestly in Python.
    const featureMaps = [];
    for (let f = 0; f < filters; f += 1) {
      const map = [];
      for (let r = 0; r < rows; r += 1) {
        const row = [];
        for (let c = 0; c < cols; c += 1) {
          row.push(Math.round(activationValues[((r * cols) + c) * filters + f] * 1e6) / 1e6);
        }
        map.push(row);
      }
      featureMaps.push(map);
    }
    return {
      heatmap,
      heatmapLowRes: normalizedLowRes,
      channelWeights: alphas,
      classifierWeights,
      predictedClass,
      targetClass: target,
      classProbability: probs[target],
      probabilities: probs,
      featureMapShape: [rows, cols, filters],
      featureMaps,
      class_names: [...CLASS_NAMES],
    };
  } finally {
    if (grads) grads.dispose();
    if (squeezed) squeezed.dispose();
    features.dispose();
    pooled.dispose();
    conv1Out.dispose();
    input.dispose();
  }
}

/**
 * Train the GAP-head twin on the same seeded fixture. Unlike trainCnn
 * the trained model is RETURNED (caller owns disposal) so the worker
 * can answer explain requests against it.
 */
async function trainGapCnn(config, emit = () => {}, shouldCancel = () => false) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new TypeError("GAP CNN training configuration must be an object.");
  }
  const sampleCount = config.sampleCount ?? 300;
  const epochs = config.epochs ?? 18;
  const batchSize = config.batchSize ?? 32;
  const learningRate = config.learningRate ?? 0.01;
  const filters1 = config.filters1 ?? 8;
  const filters2 = config.filters2 ?? 16;
  const seed = config.seed ?? 42;
  if (!Number.isInteger(sampleCount) || sampleCount < 120 || sampleCount > 900) throw new RangeError("Sample count must be between 120 and 900.");
  if (!Number.isInteger(epochs) || epochs < 5 || epochs > 80) throw new RangeError("Epochs must be between 5 and 80.");
  if (!Number.isInteger(batchSize) || batchSize < 4 || batchSize > 64) throw new RangeError("Batch size must be between 4 and 64.");
  if (!(learningRate >= 0.001 && learningRate <= 0.1)) throw new RangeError("Learning rate must be between 0.001 and 0.1.");
  if (!Number.isInteger(filters1) || filters1 < 2 || filters1 > 16) throw new RangeError("Conv1 filters must be between 2 and 16.");
  if (!Number.isInteger(filters2) || filters2 < 2 || filters2 > 32) throw new RangeError("Conv2 filters must be between 2 and 32.");
  if (!Number.isInteger(seed) || seed < 0 || seed > 0xffffffff) throw new RangeError("Seed must be a 32-bit unsigned integer.");

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeShapeDataset(sampleCount, seed);
  const { train, validation } = stratifiedShapeSplit(dataset, seed);
  const xTrain = toImageTensor(train);
  const yTrain = toLabelTensor(train);
  const xValidation = toImageTensor(validation);
  const yValidation = toLabelTensor(validation);
  const model = buildGapCnn(filters1, filters2, seed);
  const optimizer = tf.train.adam(learningRate);
  model.compile({ optimizer, loss: "categoricalCrossentropy" });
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
        const yBatch = toLabelTensor(batch);
        try {
          await model.trainOnBatch(xBatch, yBatch);
        } finally {
          xBatch.dispose();
          yBatch.dispose();
        }
      }
      const trainMetrics = multiclassMetrics(await predictRows(model, xTrain), train.map((s) => s.label));
      const validationMetrics = multiclassMetrics(await predictRows(model, xValidation), validation.map((s) => s.label));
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
    const finalMetrics = multiclassMetrics(await predictRows(model, xValidation), validation.map((s) => s.label));
    return {
      model,
      train_count: train.length,
      validation_count: validation.length,
      history,
      confusion: finalMetrics.confusion,
      final_accuracy: finalMetrics.accuracy,
      parameterCount: model.countParams(),
      architecture: gapArchitecture(filters1, filters2),
      validationSamples: validation.slice(0, 12).map((s) => ({ id: s.id, label: s.label, pixels: [...s.pixels] })),
      class_names: [...CLASS_NAMES],
      runtime: {
        tensorflowjs_version: tf.version.tfjs,
        backend: tf.getBackend(),
        seed,
      },
    };
  } catch (error) {
    model.dispose();
    throw error;
  } finally {
    optimizer.dispose();
    xTrain.dispose();
    yTrain.dispose();
    xValidation.dispose();
    yValidation.dispose();
  }
}

module.exports = {
  CLASS_NAMES,
  IMAGE_SIZE,
  buildCnn,
  buildGapCnn,
  computeTextbookGradCam,
  gapArchitecture,
  makeShapeDataset,
  trainCnn,
  trainGapCnn,
};
