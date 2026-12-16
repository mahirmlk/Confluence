"use strict";
/* eslint-disable @typescript-eslint/no-require-imports -- CommonJS mirrors the neural/cnn engine pattern. */

const tf = require("@tensorflow/tfjs");
const { createRandom } = require("../neural/neural-engine.cjs");
const { CLASS_NAMES, IMAGE_SIZE, makeShapeDataset } = require("./cnn-engine.cjs");

const PATCH_SIZE = 4;
const GRID_SIZE = IMAGE_SIZE / PATCH_SIZE;
const TOKEN_COUNT = GRID_SIZE * GRID_SIZE + 1;

const VIT_TRAIN_CONFIG = Object.freeze({
  sampleCount: 300,
  epochs: 6,
  batchSize: 32,
  learningRate: 0.003,
  heads: 2,
  blocks: 2,
  dModel: 32,
  mlpDim: 64,
  seed: 42,
});

function validateVitConfig(config) {
  if (!config || typeof config !== "object" || Array.isArray(config)) {
    throw new TypeError("ViT training configuration must be an object.");
  }
  const merged = { ...VIT_TRAIN_CONFIG, ...config };
  if (!Number.isInteger(merged.sampleCount) || merged.sampleCount < 120 || merged.sampleCount > 900) {
    throw new RangeError("Sample count must be between 120 and 900.");
  }
  if (!Number.isInteger(merged.epochs) || merged.epochs < 2 || merged.epochs > 16) {
    throw new RangeError("Epochs must be between 2 and 16.");
  }
  if (!Number.isInteger(merged.batchSize) || merged.batchSize < 4 || merged.batchSize > 64) {
    throw new RangeError("Batch size must be between 4 and 64.");
  }
  if (!(merged.learningRate >= 0.0005 && merged.learningRate <= 0.01)) {
    throw new RangeError("Learning rate must be between 0.0005 and 0.01.");
  }
  if (!Number.isInteger(merged.heads) || merged.heads < 1 || merged.heads > 4) {
    throw new RangeError("Attention heads must be between 1 and 4.");
  }
  if (!Number.isInteger(merged.blocks) || merged.blocks < 1 || merged.blocks > 4) {
    throw new RangeError("Transformer blocks must be between 1 and 4.");
  }
  if (!Number.isInteger(merged.dModel) || merged.dModel < 8 || merged.dModel > 64 || merged.dModel % merged.heads !== 0) {
    throw new RangeError("Model dimension must be between 8 and 64 and divisible by heads.");
  }
  if (!Number.isInteger(merged.mlpDim) || merged.mlpDim < 16 || merged.mlpDim > 256) {
    throw new RangeError("MLP dimension must be between 16 and 256.");
  }
  if (!Number.isInteger(merged.seed) || merged.seed < 0 || merged.seed > 0xffffffff) {
    throw new RangeError("Seed must be a 32-bit unsigned integer.");
  }
  return merged;
}

function stratifiedSplit(samples, seed) {
  const random = createRandom(seed ^ 0x51ab);
  const byClass = CLASS_NAMES.map(() => []);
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
  const flat = new Float32Array(samples.length * IMAGE_SIZE * IMAGE_SIZE);
  samples.forEach((sample, index) => flat.set(sample.pixels, index * IMAGE_SIZE * IMAGE_SIZE));
  return tf.tensor4d(flat, [samples.length, IMAGE_SIZE, IMAGE_SIZE, 1]);
}

function toOneHot(labels) {
  return tf.tidy(() => tf.oneHot(tf.tensor1d(labels, "int32"), CLASS_NAMES.length));
}

function predictProbabilities(model, xTensor) {
  return tf.tidy(() => {
    const { logits } = model.forward(xTensor, false);
    const values = Array.from(tf.softmax(logits).dataSync());
    const rows = [];
    for (let i = 0; i < values.length; i += CLASS_NAMES.length) {
      rows.push(values.slice(i, i + CLASS_NAMES.length));
    }
    return rows;
  });
}

function multiclassMetrics(probabilities, labels) {
  let correct = 0;
  let loss = 0;
  const confusion = CLASS_NAMES.map(() => CLASS_NAMES.map(() => 0));
  probabilities.forEach((probs, index) => {
    const predicted = probs.indexOf(Math.max(...probs));
    confusion[labels[index]][predicted] += 1;
    if (predicted === labels[index]) correct += 1;
    loss += -Math.log(Math.max(probs[labels[index]], 1e-12));
  });
  return {
    accuracy: correct / Math.max(1, labels.length),
    loss: loss / Math.max(1, labels.length),
    confusion,
  };
}

function wrapVariable(initialTensor, name) {
  const variable = tf.variable(initialTensor, true, name);
  // tf.variable copies the data; the initial tensor handle must be released.
  initialTensor.dispose();
  return variable;
}

function initVariable(random, shape, scale, name) {
  const size = shape.reduce((total, dim) => total * dim, 1);
  const values = new Float32Array(size);
  const fanIn = shape[0];
  const fanOut = shape.length > 1 ? shape[1] : shape[0];
  const bound = Math.sqrt(6 / (fanIn + fanOut)) * scale;
  for (let i = 0; i < size; i += 1) values[i] = (random() * 2 - 1) * bound;
  return wrapVariable(tf.tensor(values, shape), name);
}

function constantVariable(fill, shape, name) {
  return wrapVariable(tf.fill(shape, fill), name);
}

/**
 * Hand-rolled small Vision Transformer in TF.js core ops (no high-level
 * layer API, so every projection is an explicit trainable variable and
 * tf.train.adam can backprop through the whole graph).
 *
 * Input 16×16 → 4×4 patches → 16 patch tokens + CLS → add position
 * embeddings → `blocks` pre-LN transformer blocks (multi-head
 * bidirectional self-attention + 2-layer MLP) → CLS vector → dense(3).
 */
function buildVitModel(config) {
  const { dModel, heads, blocks, mlpDim, seed } = config;
  const headDim = dModel / heads;
  const random = createRandom(seed);
  const patchDim = PATCH_SIZE * PATCH_SIZE;

  const variables = [];
  const register = (variable) => {
    variables.push(variable);
    return variable;
  };

  const patchW = register(initVariable(random, [patchDim, dModel], 1, "patchW"));
  const patchB = register(constantVariable(0, [dModel], "patchB"));
  const position = register(initVariable(random, [TOKEN_COUNT, dModel], 0.5, "position"));
  const clsToken = register(initVariable(random, [1, 1, dModel], 0.5, "cls"));
  const headW = register(initVariable(random, [dModel, CLASS_NAMES.length], 1, "headW"));
  const headB = register(constantVariable(0, [CLASS_NAMES.length], "headB"));

  const blockWeights = [];
  for (let index = 0; index < blocks; index += 1) {
    const prefix = `b${index}`;
    blockWeights.push({
      ln1g: register(constantVariable(1, [dModel], `${prefix}ln1g`)),
      ln1b: register(constantVariable(0, [dModel], `${prefix}ln1b`)),
      wq: register(initVariable(random, [dModel, dModel], 1, `${prefix}wq`)),
      wk: register(initVariable(random, [dModel, dModel], 1, `${prefix}wk`)),
      wv: register(initVariable(random, [dModel, dModel], 1, `${prefix}wv`)),
      wo: register(initVariable(random, [dModel, dModel], 1, `${prefix}wo`)),
      bo: register(constantVariable(0, [dModel], `${prefix}bo`)),
      ln2g: register(constantVariable(1, [dModel], `${prefix}ln2g`)),
      ln2b: register(constantVariable(0, [dModel], `${prefix}ln2b`)),
      w1: register(initVariable(random, [dModel, mlpDim], 1, `${prefix}w1`)),
      b1: register(constantVariable(0, [mlpDim], `${prefix}b1`)),
      w2: register(initVariable(random, [mlpDim, dModel], 1, `${prefix}w2`)),
      b2: register(constantVariable(0, [dModel], `${prefix}b2`)),
    });
  }

  // TF.js BatchMatMul gradients mishandle 3-D × 2-D operands; routing dense
  // projections through a 2-D reshape keeps backprop exact (verified by training).
  function dense3(x, w, b) {
    const shape = x.shape;
    const flat = x.reshape([-1, shape[2]]);
    const projected = flat.matMul(w);
    const biased = b ? projected.add(b) : projected;
    return biased.reshape(shape.slice(0, 2).concat([w.shape[1]]));
  }

  function layerNorm(x, gamma, beta) {
    const mean = tf.mean(x, -1, true);
    const variance = tf.mean(tf.square(tf.sub(x, mean)), -1, true);
    return tf.add(tf.mul(tf.div(tf.sub(x, mean), tf.sqrt(tf.add(variance, 1e-5))), gamma), beta);
  }

  function forward(images, collectAttention = false) {
    const batch = images.shape[0];
    const reshaped = images.reshape([batch, GRID_SIZE, PATCH_SIZE, GRID_SIZE, PATCH_SIZE, 1]);
    const patches = reshaped.transpose([0, 1, 3, 2, 4, 5]).reshape([batch, TOKEN_COUNT - 1, patchDim]);
    const cls = clsToken.tile([batch, 1, 1]);
    let x = tf.concat([cls, dense3(patches, patchW, patchB)], 1).add(position.reshape([1, TOKEN_COUNT, dModel]));
    const embedding = x;
    const attentions = [];
    for (const weights of blockWeights) {
      const h = layerNorm(x, weights.ln1g, weights.ln1b);
      const q = dense3(h, weights.wq).reshape([batch, TOKEN_COUNT, heads, headDim]).transpose([0, 2, 1, 3]);
      const k = dense3(h, weights.wk).reshape([batch, TOKEN_COUNT, heads, headDim]).transpose([0, 2, 1, 3]);
      const v = dense3(h, weights.wv).reshape([batch, TOKEN_COUNT, heads, headDim]).transpose([0, 2, 1, 3]);
      const scores = tf.div(q.matMul(k.transpose([0, 1, 3, 2])), Math.sqrt(headDim));
      const attention = tf.softmax(scores, -1);
      if (collectAttention) attentions.push(attention);
      const mixed = attention.matMul(v).transpose([0, 2, 1, 3]).reshape([batch, TOKEN_COUNT, dModel]);
      x = tf.add(x, dense3(mixed, weights.wo, weights.bo));
      const h2 = layerNorm(x, weights.ln2g, weights.ln2b);
      const mlp = dense3(tf.relu(dense3(h2, weights.w1, weights.b1)), weights.w2, weights.b2);
      x = tf.add(x, mlp);
    }
    const clsOut = x.slice([0, 0, 0], [batch, 1, dModel]).reshape([batch, dModel]);
    const logits = clsOut.matMul(headW).add(headB);
    return { logits, attentions, embedding };
  }

  const parameterCount = variables.reduce((total, variable) => total + variable.size, 0);
  return { forward, variables, parameterCount };
}

function tokenLabels() {
  const labels = ["CLS"];
  for (let index = 0; index < GRID_SIZE * GRID_SIZE; index += 1) labels.push(`patch ${index}`);
  return labels;
}

function averageHeads(headTensors, tokenCount) {
  // headTensors: [heads][tokens][tokens] for the first batch item.
  const averaged = [];
  for (let row = 0; row < tokenCount; row += 1) {
    const outRow = [];
    for (let col = 0; col < tokenCount; col += 1) {
      let total = 0;
      for (const head of headTensors) total += head[row][col];
      outRow.push(total / headTensors.length);
    }
    averaged.push(outRow);
  }
  return averaged;
}

function analyzeSelected(model, sample) {
  const input = toImageTensor([sample]);
  try {
    return tf.tidy(() => {
      const { logits, attentions, embedding } = model.forward(input, true);
      const probabilities = Array.from(tf.softmax(logits).dataSync());
      const embeddingValues = embedding.arraySync()[0];
      const norms = embeddingValues.map((vector) => Math.sqrt(vector.reduce((sum, value) => sum + value * value, 0)));
      const blockDetails = attentions.map((attention, index) => {
        const [headsData] = attention.arraySync();
        return {
          block: index + 1,
          heads: headsData,
          head_averaged: averageHeads(headsData, TOKEN_COUNT),
        };
      });
      return {
        probabilities,
        predicted_class: probabilities.indexOf(Math.max(...probabilities)),
        token_norms: norms,
        blocks: blockDetails,
      };
    });
  } finally {
    input.dispose();
  }
}

function multiclassEvaluate(model, xTensor, labels) {
  return multiclassMetrics(predictProbabilities(model, xTensor), labels);
}

async function trainVit(config, emit = () => {}, shouldCancel = () => false) {
  const resolved = validateVitConfig(config);
  const { sampleCount, epochs, batchSize, learningRate, heads, blocks, dModel, mlpDim, seed } = resolved;

  await tf.setBackend("cpu");
  await tf.ready();
  const dataset = makeShapeDataset(sampleCount, seed);
  const { train, validation } = stratifiedSplit(dataset, seed);
  const xTrain = toImageTensor(train);
  const yTrain = toOneHot(train.map((sample) => sample.label));
  const xValidation = toImageTensor(validation);
  const yValidation = toOneHot(validation.map((sample) => sample.label));
  const model = buildVitModel(resolved);
  const optimizer = tf.train.adam(learningRate);
  const shuffleRandom = createRandom(seed ^ 0x9e3779b9);
  const history = [];
  const labelsTrain = train.map((sample) => sample.label);
  const labelsValidation = validation.map((sample) => sample.label);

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
        const j = Math.floor(shuffleRandom() * (i + 1));
        [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]];
      }
      for (let start = 0; start < shuffled.length; start += batchSize) {
        if (shouldCancel()) throw new Error("Training canceled.");
        const batch = shuffled.slice(start, Math.min(start + batchSize, shuffled.length));
        const xBatch = toImageTensor(batch);
        const yBatch = toOneHot(batch.map((sample) => sample.label));
        try {
          const cost = optimizer.minimize(
            () => tf.tidy(() => {
              const { logits } = model.forward(xBatch, false);
              const probs = tf.softmax(logits);
              return tf.mean(tf.sum(tf.mul(yBatch, tf.log(tf.clipByValue(probs, 1e-9, 1))), -1)).mul(-1);
            }),
            true,
            model.variables,
          );
          if (cost) cost.dispose();
        } finally {
          xBatch.dispose();
          yBatch.dispose();
        }
      }
      const trainMetrics = multiclassEvaluate(model, xTrain, labelsTrain);
      const validationMetrics = multiclassEvaluate(model, xValidation, labelsValidation);
      if (![trainMetrics.accuracy, trainMetrics.loss, validationMetrics.accuracy, validationMetrics.loss].every(Number.isFinite)) {
        throw new Error("ViT training diverged to non-finite loss; lower the learning rate.");
      }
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

    const finalMetrics = multiclassEvaluate(model, xValidation, labelsValidation);
    // Least-confident among the first 12 validation samples: attention on an
    // easy p≈1 sample shows a saturated model, not how it routes ambiguous inputs.
    const probeTensor = toImageTensor(validation.slice(0, 12));
    const probeProbs = predictProbabilities(model, probeTensor);
    probeTensor.dispose();
    let selected = validation[0];
    let selectedProb = probeProbs[0][selected.label];
    probeProbs.forEach((probs, index) => {
      const probability = probs[validation[index].label];
      if (probability < selectedProb) {
        selectedProb = probability;
        selected = validation[index];
      }
    });
    const analyzed = analyzeSelected(model, selected);
    const labels = tokenLabels();
    return {
      dataset: dataset.slice(0, 9),
      train_count: train.length,
      validation_count: validation.length,
      history,
      confusion: finalMetrics.confusion,
      final_accuracy: finalMetrics.accuracy,
      final_loss: finalMetrics.loss,
      parameterCount: model.parameterCount,
      architecture: `patch${PATCH_SIZE}(${TOKEN_COUNT - 1} tokens)+CLS → ${blocks}×[LayerNorm→MHSA(${heads} heads, d=${dModel})→LayerNorm→MLP(${mlpDim})] → CLS dense(${CLASS_NAMES.length},softmax)`,
      selected_sample: selected,
      probabilities: analyzed.probabilities,
      predicted_class: analyzed.predicted_class,
      token_labels: labels,
      token_norms: analyzed.token_norms,
      attention: {
        patch_size: PATCH_SIZE,
        grid_size: GRID_SIZE,
        token_count: TOKEN_COUNT,
        heads,
        blocks: analyzed.blocks,
      },
      class_names: [...CLASS_NAMES],
      runtime: {
        tensorflowjs_version: tf.version.tfjs,
        backend: tf.getBackend(),
        seed,
      },
    };
  } finally {
    optimizer.dispose();
    for (const variable of model.variables) variable.dispose();
    xTrain.dispose();
    yTrain.dispose();
    xValidation.dispose();
    yValidation.dispose();
  }
}

module.exports = {
  CLASS_NAMES,
  GRID_SIZE,
  PATCH_SIZE,
  TOKEN_COUNT,
  VIT_TRAIN_CONFIG,
  buildVitModel,
  tokenLabels,
  trainVit,
  validateVitConfig,
};
