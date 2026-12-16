const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const { makeShapeDataset, trainCnn } = require("../src/app/labs/vision/cnn-engine.cjs");
const { evaluateDetections, intersectionOverUnion, nonMaximumSuppression } = require("@confluence/vision-core/detection-core");

test("synthetic shape dataset is seeded, balanced, and bounded", () => {
  const first = makeShapeDataset(300, 42);
  const second = makeShapeDataset(300, 42);
  assert.deepEqual(first, second);
  assert.equal(first.length, 300);
  for (const sample of first) {
    assert.equal(sample.pixels.length, 256);
    assert.ok(sample.pixels.every((v) => v >= 0 && v <= 1));
  }
  const counts = [0, 0, 0];
  for (const s of first) counts[s.label] += 1;
  assert.deepEqual(counts, [100, 100, 100]);
  assert.throws(() => makeShapeDataset(10, 42), /between 120 and 900/);
});

test("CNN learns synthetic shapes with measured feature maps, occlusion, and no tensor leak", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const before = tf.memory().numTensors;
  const result = await trainCnn({
    sampleCount: 300, epochs: 10, batchSize: 32, learningRate: 0.01, filters1: 4, filters2: 8, seed: 42,
  });
  assert.ok(result.final_accuracy >= 0.9, `accuracy ${result.final_accuracy}`);
  assert.equal(result.confusion.length, 3);
  assert.equal(result.confusion.flat().reduce((s, v) => s + v, 0), result.validation_count);
  assert.equal(result.feature_maps.length, 4);
  assert.equal(result.feature_maps[0].length, 16);
  assert.equal(result.feature_maps[0][0].length, 16);
  assert.ok(result.feature_maps.flat(2).every(Number.isFinite));
  assert.ok(Math.max(...result.feature_maps.flat(2)) > 0, "ReLU feature maps have positive activations");
  assert.equal(result.occlusion.drops.length, 4);
  assert.ok(result.occlusion.drops.every((row) => row.length === 4 && row.every((v) => v >= -1 && v <= 1)));
  assert.ok(result.parameterCount > 0);
  // Grad-CAM-style localization (exact logit contributions for this flatten head):
  assert.equal(result.gradcam.heatmap.length, 8);
  assert.ok(result.gradcam.heatmap.every((row) => row.length === 8 && row.every((v) => v >= 0 && v <= 1)));
  assert.ok(Math.abs(Math.max(...result.gradcam.heatmap.flat()) - 1) < 1e-9, "heatmap is max-normalized");
  assert.equal(result.gradcam.channelContributions.length, 8);
  assert.ok(result.gradcam.channelContributions.every(Number.isFinite));
  assert.equal(result.gradcam.classIndex, result.selected_sample.label, "localizes the predicted (correct) class");
  const heatValues = result.gradcam.heatmap.flat();
  const totalHeat = heatValues.reduce((s, v) => s + v, 0);
  const top8 = [...heatValues].sort((a, b) => b - a).slice(0, 8).reduce((s, v) => s + v, 0);
  assert.ok(totalHeat > 0 && top8 / totalHeat >= 0.4, `heat should concentrate (top8 share ${(top8 / totalHeat).toFixed(2)})`);
  assert.equal(tf.memory().numTensors, before, "CNN training returns tensor count to baseline");
});

test("invalid CNN configs reject before training", async () => {
  await assert.rejects(trainCnn({ epochs: 2 }), /Epochs/);
  await assert.rejects(trainCnn({ learningRate: 5 }), /Learning rate/);
  await assert.rejects(trainCnn({ filters1: 99 }), /Conv1 filters/);
  await assert.rejects(trainCnn({ sampleCount: 30 }), /Sample count/);
});

test("IoU matches hand-computed geometry including disjoint and contained boxes", () => {
  assert.equal(intersectionOverUnion({ x: 0, y: 0, width: 2, height: 2 }, { x: 0, y: 0, width: 2, height: 2 }), 1);
  assert.equal(intersectionOverUnion({ x: 0, y: 0, width: 2, height: 2 }, { x: 5, y: 5, width: 2, height: 2 }), 0);
  // Half overlap in x: intersection 1*2=2, union 4+4-2=6 -> 1/3.
  assert.ok(Math.abs(intersectionOverUnion({ x: 0, y: 0, width: 2, height: 2 }, { x: 1, y: 0, width: 2, height: 2 }) - 1 / 3) < 1e-12);
  // Contained: intersection 1, union 4 -> 0.25.
  assert.ok(Math.abs(intersectionOverUnion({ x: 0, y: 0, width: 2, height: 2 }, { x: 0.5, y: 0.5, width: 1, height: 1 }) - 0.25) < 1e-12);
  assert.throws(() => intersectionOverUnion({ x: 0, y: 0, width: 0, height: 1 }, { x: 0, y: 0, width: 1, height: 1 }), /positive/);
});

test("NMS suppresses duplicates per label and respects the score threshold", () => {
  const detections = [
    { x: 0, y: 0, width: 10, height: 10, score: 0.9, label: "bar" },
    { x: 1, y: 1, width: 10, height: 10, score: 0.8, label: "bar" },
    { x: 1, y: 1, width: 10, height: 10, score: 0.7, label: "plus" },
    { x: 50, y: 50, width: 10, height: 10, score: 0.3, label: "bar" },
  ];
  const kept = nonMaximumSuppression(detections, { iouThreshold: 0.5, scoreThreshold: 0.5 });
  assert.equal(kept.length, 2, "duplicate bar suppressed; low-score dropped; plus kept (different label)");
  assert.deepEqual(kept.map((d) => d.score), [0.9, 0.7]);
  assert.throws(() => nonMaximumSuppression([{ x: 0, y: 0, width: 1, height: 1, score: 2 }]), /score/);
});

test("detection evaluation matches greedy matching on known fixtures", () => {
  const truth = [
    { x: 0, y: 0, width: 10, height: 10, label: "bar" },
    { x: 30, y: 30, width: 10, height: 10, label: "plus" },
  ];
  const predictions = [
    { x: 0, y: 0, width: 10, height: 10, label: "bar" },
    { x: 31, y: 30, width: 10, height: 10, label: "plus" },
    { x: 60, y: 60, width: 5, height: 5, label: "bar" },
  ];
  const metrics = evaluateDetections(truth, predictions, { iouThreshold: 0.5 });
  assert.equal(metrics.truePositives, 2);
  assert.equal(metrics.falsePositives, 1);
  assert.equal(metrics.falseNegatives, 0);
  assert.ok(Math.abs(metrics.precision - 2 / 3) < 1e-12);
  assert.equal(metrics.recall, 1);
  const empty = evaluateDetections(truth, []);
  assert.equal(empty.precision, null, "no predictions -> precision unavailable, not fake zero");
  assert.equal(empty.recall, 0);
});

test("vision lab mounts CNN and detection sections with honest scope copy", () => {
  const lab = fs.readFileSync(path.join(__dirname, "../src/app/labs/vision/VisionLab.tsx"), "utf8");
  const section = fs.readFileSync(path.join(__dirname, "../src/app/labs/vision/CnnSection.tsx"), "utf8");
  assert.match(lab, /<CnnSection \/>/u);
  assert.match(lab, /<DetectionSection \/>/u);
  assert.match(section, /cnn\.worker\.ts/u);
  assert.match(section, /nonMaximumSuppression/u);
  assert.match(section, /Grad-CAM is not claimed|not claimed/iu);
  assert.doesNotMatch(section, /fetch\(/u);
});
