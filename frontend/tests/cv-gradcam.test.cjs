const assert = require("node:assert/strict");
const test = require("node:test");

const engine = require("../src/app/labs/vision/cnn-engine.cjs");

function argmaxCell(heatmap) {
  let best = -1;
  let bx = 0;
  let by = 0;
  heatmap.forEach((row, y) => row.forEach((v, x) => {
    if (v > best) { best = v; bx = x; by = y; }
  }));
  return { x: bx, y: by, value: best };
}

test("GAP identity: backpropagated Grad-CAM weights equal classifier weights / (H*W) on an untrained seeded model", () => {
  const model = engine.buildGapCnn(4, 8, 1234);
  try {
    const [sample] = engine.makeShapeDataset(120, 99);
    const result = engine.computeTextbookGradCam(model, sample);
    const [rows, cols, filters] = result.featureMapShape;
    assert.equal(filters, 8);
    assert.equal(result.channelWeights.length, filters);
    assert.equal(result.classifierWeights.length, filters);
    const z = rows * cols;
    result.channelWeights.forEach((alpha, k) => {
      const expected = result.classifierWeights[k] / z;
      assert.ok(Math.abs(alpha - expected) < 1e-5, `alpha[${k}]=${alpha} expected ${expected}`);
    });
    // Heatmap contract: 16x16, finite, non-negative (ReLU), max normalized to 1 when signal exists.
    assert.equal(result.heatmap.length, 16);
    assert.equal(result.heatmap[0].length, 16);
    const flat = result.heatmap.flat();
    assert.ok(flat.every((v) => Number.isFinite(v) && v >= 0));
    assert.ok(Math.abs(Math.max(...flat) - 1) < 1e-9, "heatmap normalized to max 1");
    assert.equal(result.predictionClass, undefined, "no invented fields");
    assert.ok(Number.isInteger(result.predictedClass));
  } finally {
    model.dispose();
  }
});

test("target class override retargets the weights to that class column", () => {
  const model = engine.buildGapCnn(4, 8, 77);
  try {
    const [sample] = engine.makeShapeDataset(120, 7);
    const auto = engine.computeTextbookGradCam(model, sample);
    const other = (auto.predictedClass + 1) % 3;
    const manual = engine.computeTextbookGradCam(model, sample, other);
    assert.equal(manual.targetClass, other);
    assert.notDeepEqual(manual.channelWeights, auto.channelWeights);
    const [rows, cols] = manual.featureMapShape;
    manual.channelWeights.forEach((alpha, k) => {
      assert.ok(Math.abs(alpha - manual.classifierWeights[k] / (rows * cols)) < 1e-5);
    });
  } finally {
    model.dispose();
  }
});

test("trained GAP model localizes the true bar (peak inside the shape bbox) with honest accuracy", async () => {
  const trained = await engine.trainGapCnn({
    sampleCount: 300, epochs: 15, batchSize: 32, learningRate: 0.01, filters1: 8, filters2: 16, seed: 42,
  });
  try {
    assert.ok(trained.final_accuracy >= 0.75, `validation accuracy ${trained.final_accuracy} below 0.75`);
    assert.match(trained.architecture, /global-average-pool/u);
    // Find a correctly classified horizontal-bar validation sample deterministically.
    let checked = 0;
    for (const sample of trained.validationSamples) {
      if (sample.label !== 0) continue;
      const result = engine.computeTextbookGradCam(trained.model, sample);
      if (result.predictedClass !== 0) continue;
      checked += 1;
      // True bar bbox from pixels > 0.5, expanded by 2px tolerance.
      let minX = 99; let maxX = -1; let minY = 99; let maxY = -1;
      sample.pixels.forEach((v, i) => {
        if (v > 0.5) {
          const x = i % 16; const y = Math.floor(i / 16);
          minX = Math.min(minX, x); maxX = Math.max(maxX, x);
          minY = Math.min(minY, y); maxY = Math.max(maxY, y);
        }
      });
      const peak = argmaxCell(result.heatmap);
      assert.ok(
        peak.x >= minX - 2 && peak.x <= maxX + 2 && peak.y >= minY - 2 && peak.y <= maxY + 2,
        `peak (${peak.x},${peak.y}) outside expanded bar bbox x[${minX-2},${maxX+2}] y[${minY-2},${maxY+2}]`,
      );
      break;
    }
    assert.ok(checked >= 1, "expected at least one correctly classified horizontal-bar validation sample");
  } finally {
    trained.model.dispose();
  }
});
