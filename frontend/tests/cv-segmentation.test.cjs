const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const {
  makeSegmentationDataset,
  segmentationMetrics,
  trainSegmentation,
} = require("../src/app/labs/vision/segmentation-engine.cjs");

test("segmentation dataset is seeded with exact foreground masks", () => {
  const first = makeSegmentationDataset(300, 42);
  assert.deepEqual(first, makeSegmentationDataset(300, 42));
  for (const sample of first) {
    assert.equal(sample.pixels.length, 256);
    assert.equal(sample.mask.length, 256);
    assert.ok(sample.mask.every((v) => v === 0 || v === 1));
    assert.ok(sample.mask.reduce((s, v) => s + v, 0) > 0, "every sample has foreground");
    // Noisy pixels at masked positions stay bright (mask ⊆ bright pixels up to noise).
    for (let k = 0; k < 256; k += 1) {
      if (sample.mask[k] === 1) assert.ok(sample.pixels[k] > 0.4, `masked pixel ${k} should be bright`);
    }
  }
  assert.throws(() => makeSegmentationDataset(10, 42), /between 120 and 900/);
});

test("segmentation metrics match hand-computed IoU/Dice/pixel accuracy", () => {
  const probabilities = [[0.9, 0.1, 0.6, 0.4]];
  const masks = [[1, 0, 0, 1]];
  // predicted [1,0,1,0], actual [1,0,0,1]: TP=1, FP=1, FN=1, TN=1
  const metrics = segmentationMetrics(probabilities, masks);
  assert.equal(metrics.tp, 1);
  assert.equal(metrics.fp, 1);
  assert.equal(metrics.fn, 1);
  assert.ok(Math.abs(metrics.foregroundIoU - 1 / 3) < 1e-12);
  assert.ok(Math.abs(metrics.dice - 0.5) < 1e-12);
  assert.ok(Math.abs(metrics.pixelAccuracy - 0.5) < 1e-12);
  const perfect = segmentationMetrics([[1, 0]], [[1, 0]]);
  assert.equal(perfect.foregroundIoU, 1);
  assert.equal(perfect.dice, 1);
});

test("encoder-decoder learns masks to high validation IoU with no tensor leak", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const before = tf.memory().numTensors;
  const result = await trainSegmentation({
    sampleCount: 300, epochs: 10, batchSize: 32, learningRate: 0.01, filters1: 4, filters2: 8, seed: 42,
  });
  assert.ok(result.final_metrics.foregroundIoU >= 0.8, `IoU ${result.final_metrics.foregroundIoU}`);
  assert.ok(result.final_metrics.dice >= result.final_metrics.foregroundIoU);
  assert.ok(result.final_metrics.pixelAccuracy >= 0.95);
  assert.ok(result.history.at(-1).validation_iou > result.history[0].validation_iou);
  assert.equal(result.predicted_mask.length, 16);
  assert.equal(result.predicted_mask[0].length, 16);
  assert.equal(result.predicted_probabilities.length, 16);
  assert.ok(result.predicted_probabilities.flat().every((v) => v >= 0 && v <= 1));
  assert.ok(result.parameterCount > 0);
  assert.equal(tf.memory().numTensors, before, "segmentation training restores tensor count");
});

test("invalid segmentation configs reject before training", async () => {
  await assert.rejects(trainSegmentation({ epochs: 2 }), /Epochs/);
  await assert.rejects(trainSegmentation({ learningRate: 5 }), /Learning rate/);
  await assert.rejects(trainSegmentation({ filters2: 99 }), /Bottleneck filters/);
});

test("vision lab mounts the segmentation section with honest scope copy", () => {
  const lab = fs.readFileSync(path.join(__dirname, "../src/app/labs/vision/VisionLab.tsx"), "utf8");
  const section = fs.readFileSync(path.join(__dirname, "../src/app/labs/vision/SegmentationSection.tsx"), "utf8");
  assert.match(lab, /<SegmentationSection \/>/u);
  assert.match(section, /segmentation\.worker\.ts/u);
  assert.match(section, /foreground IoU/iu);
  assert.match(section, /No pretrained weights or real images/iu);
  assert.doesNotMatch(section, /fetch\(/u);
});
