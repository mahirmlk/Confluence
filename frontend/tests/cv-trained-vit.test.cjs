const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const engine = require("../src/app/labs/vision/vit-engine.cjs");

test("ViT config validation rejects unsupported shapes before training", () => {
  assert.throws(() => engine.validateVitConfig({ epochs: 1 }), /Epochs/);
  assert.throws(() => engine.validateVitConfig({ learningRate: 5 }), /Learning rate/);
  assert.throws(() => engine.validateVitConfig({ sampleCount: 30 }), /Sample count/);
  assert.throws(() => engine.validateVitConfig({ heads: 9 }), /Attention heads/);
  assert.throws(() => engine.validateVitConfig({ heads: 3, dModel: 32 }), /divisible by heads/);
  assert.throws(() => engine.validateVitConfig({ blocks: 0 }), /Transformer blocks/);
  assert.throws(() => engine.validateVitConfig({ dModel: 4 }), /Model dimension/);
  assert.throws(() => engine.validateVitConfig({ mlpDim: 8 }), /MLP dimension/);
  assert.throws(() => engine.validateVitConfig({ seed: -1 }), /Seed/);
  assert.deepEqual(engine.tokenLabels().slice(0, 4), ["CLS", "patch 0", "patch 1", "patch 2"]);
  assert.equal(engine.tokenLabels().length, 17);
});

test("trained ViT learns synthetic shapes end-to-end with real CLS attention and no tensor leak", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const before = tf.memory().numTensors;
  const result = await engine.trainVit({ sampleCount: 120, epochs: 4 }, () => {}, () => false);
  assert.ok(result.final_accuracy >= 0.7, `accuracy ${result.final_accuracy}`);
  assert.ok(result.final_accuracy > result.history[0].validation_accuracy, "training improves held-out accuracy");
  assert.equal(result.history.length, 4);
  assert.equal(result.confusion.length, 3);
  assert.equal(result.confusion.flat().reduce((sum, value) => sum + value, 0), result.validation_count);
  assert.equal(result.train_count + result.validation_count, 120);
  assert.equal(result.parameterCount, 18115);
  assert.match(result.architecture, /MHSA\(2 heads, d=32\)/u);
  assert.equal(result.probabilities.length, 3);
  assert.ok(Math.abs(result.probabilities.reduce((sum, value) => sum + value, 0) - 1) < 1e-5);
  assert.equal(result.predicted_class, result.probabilities.indexOf(Math.max(...result.probabilities)));
  assert.equal(result.attention.token_count, 17);
  assert.equal(result.attention.blocks.length, 2);
  assert.equal(result.attention.heads, 2);
  for (const block of result.attention.blocks) {
    assert.equal(block.heads.length, 2);
    for (const head of block.heads) {
      assert.equal(head.length, 17);
      assert.ok(head.every((row) => row.length === 17 && row.every((value) => value >= 0 && value <= 1)));
      assert.ok(head.every((row) => Math.abs(row.reduce((sum, value) => sum + value, 0) - 1) < 1e-5), "softmax rows sum to 1");
    }
    assert.equal(block.head_averaged.length, 17);
    for (let row = 0; row < 17; row += 1) {
      for (let col = 0; col < 17; col += 1) {
        const expected = (block.heads[0][row][col] + block.heads[1][row][col]) / 2;
        assert.ok(Math.abs(block.head_averaged[row][col] - expected) < 1e-9, "head-averaged matrix is the exact mean of heads");
      }
    }
  }
  assert.equal(result.token_labels.length, 17);
  assert.equal(result.token_norms.length, 17);
  assert.ok(result.token_norms.every((value) => Number.isFinite(value) && value > 0));
  assert.equal(result.selected_sample.pixels.length, 256);
  assert.equal(result.class_names.length, 3);
  assert.equal(tf.memory().numTensors, before, "trained ViT returns tensor count to baseline");
});

test("vision lab mounts the trained ViT section between untrained ViT and multimodal retrieval", () => {
  const root = path.resolve(__dirname, "../src/app/labs/vision");
  const lab = fs.readFileSync(path.join(root, "VisionLab.tsx"), "utf8");
  const section = fs.readFileSync(path.join(root, "TrainedVitSection.tsx"), "utf8");
  const worker = fs.readFileSync(path.join(root, "vit.worker.ts"), "utf8");
  assert.match(lab, /<TrainedVitSection \/>/u);
  const vitIndex = lab.indexOf("<VitSection />");
  const trainedIndex = lab.indexOf("<TrainedVitSection />");
  const multimodalIndex = lab.indexOf("<MultimodalSection />");
  assert.ok(vitIndex > -1 && trainedIndex > vitIndex && multimodalIndex > trainedIndex, "trained ViT mounts after untrained ViT and before multimodal retrieval");
  assert.match(section, /vit\.worker\.ts/u);
  assert.match(section, /trained end-to-end from scratch/u);
  assert.match(section, /No pretrained weights, no photos/u);
  assert.match(section, /not causal explanations/u);
  assert.match(section, /no real images, no face recognition or sensitive-attribute inference/u);
  assert.doesNotMatch(section, /fetch\(/u);
  assert.match(worker, /from "\.\/vit-engine\.cjs"/u);
  assert.match(worker, /vitEngine\.trainVit/u);
  assert.match(worker, /vitEngine\.validateVitConfig/u);
  assert.match(worker, /type: "cancel"/u);
});
