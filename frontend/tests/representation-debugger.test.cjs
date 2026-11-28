const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const { analyzeRepresentations, buildPyTorchReference, MAX_SAMPLES } = require("../src/app/labs/neural/representation-debugger.cjs");

function checkpoint() {
  return [
    { name: "hidden_tanh", weights: [
      { shape: [2, 2], values: [1, 0, 0, 1] },
      { shape: [2], values: [0, 0] },
    ] },
    { name: "output_sigmoid", weights: [
      { shape: [2, 1], values: [1, -1] },
      { shape: [1], values: [0] },
    ] },
  ];
}

function samples() {
  return [
    { id: 0, x: -1, y: -1, label: 0, split: "train" },
    { id: 1, x: 1, y: 1, label: 0, split: "validation" },
    { id: 2, x: -1, y: 1, label: 1, split: "train" },
    { id: 3, x: 1, y: -1, label: 1, split: "validation" },
  ];
}

test("representation inspection measures the selected checkpoint over bounded real samples", () => {
  const result = analyzeRepresentations(checkpoint(), samples());
  assert.equal(result.sample_count, 4);
  assert.equal(result.analyzed_count, 4);
  assert.deepEqual(result.class_counts, [2, 2]);
  assert.equal(result.units.length, 2);
  assert.ok(Math.abs(result.points[0].hidden_activation[0] - Math.tanh(-1)) < 1e-12);
  assert.ok(result.points.every((point) => point.hidden_gradient.every(Number.isFinite)));
  assert.equal(result.gradient_rms_by_layer.length, 2);
  assert.ok(result.gradient_rms_by_layer.every((layer) => layer.finite && layer.rms >= 0));
  assert.ok(result.class_separation);
  assert.match(result.class_separation.definition, /descriptive, not a standardized score/);
});

test("inspection flags malformed input/labels and checkpoint non-finite values", () => {
  const bad = [...samples(), { id: 4, x: Number.NaN, y: 0, label: 1 }, { id: 5, x: 0, y: 0, label: 2 }];
  const result = analyzeRepresentations(checkpoint(), bad);
  assert.deepEqual(result.invalid_samples, [4, 5]);
  assert.equal(result.analyzed_count, 4);
  const unsafe = checkpoint();
  unsafe[0].weights[0].values[0] = Number.NaN;
  const unsafeResult = analyzeRepresentations(unsafe, samples());
  assert.equal(unsafeResult.non_finite_weight_count, 1);
  assert.equal(unsafeResult.analyzed_count, 0);
});

test("tanh saturation and low-response rates use their stated thresholds", () => {
  const result = analyzeRepresentations(checkpoint(), [
    { id: 0, x: 10, y: 0, label: 0 },
    { id: 1, x: 10, y: 0, label: 1 },
  ]);
  assert.equal(result.units[0].saturation_rate, 1);
  assert.equal(result.units[0].low_response_rate, 0);
  assert.equal(result.units[1].low_response_rate, 1);
  assert.equal(result.units[1].saturation_rate, 0);
});

test("inspection rejects empty, oversized and incompatible checkpoint inputs", () => {
  assert.throws(() => analyzeRepresentations(checkpoint(), []), /1–512/);
  assert.throws(() => analyzeRepresentations(checkpoint(), Array.from({ length: MAX_SAMPLES + 1 }, (_, id) => ({ id, x: 0, y: 0, label: 0 }))), /1–512/);
  assert.throws(() => analyzeRepresentations([], samples()), /two-layer XOR checkpoint/);
});

test("PyTorch reference export embeds the selected checkpoint, exact split, metrics and training loop", () => {
  const input = samples();
  const source = buildPyTorchReference({
    weights: checkpoint(),
    samples: input,
    trainIds: [0, 2],
    validationIds: [1, 3],
    config: { hiddenUnits: 2, epochs: 20, batchSize: 4, learningRate: 0.08, optimizer: "adam", seed: 42, sampleCount: 4 },
    epoch: 12,
    metrics: { train_loss: 0.1, validation_loss: 0.2, train_accuracy: 1, validation_accuracy: 1 },
    predictions: input.map((sample) => {
      const result = analyzeRepresentations(checkpoint(), [sample]);
      return result.points[0].probability;
    }),
  });
  assert.match(source, /class XorMLP/);
  assert.match(source, /def train_reference/);
  assert.match(source, /checkpoint_epoch/);
  assert.match(source, /exact seeded sample values and recorded split IDs/i);
  assert.match(source, /"validation_loss": 0.2/);
  assert.match(source, /"validation_ids": \[\s*1,\s*3\s*\]/);
  if (process.env.EXPORT_REFERENCE_PATH) fs.writeFileSync(process.env.EXPORT_REFERENCE_PATH, source, "utf8");
  assert.throws(() => buildPyTorchReference({
    weights: checkpoint(), samples: input, trainIds: [0, 2], validationIds: [0, 3],
    config: { hiddenUnits: 2, epochs: 20, batchSize: 4, learningRate: 0.08, optimizer: "adam", seed: 42, sampleCount: 4 },
    epoch: 12, metrics: {}, predictions: [],
  }), /partition/);
});
