const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const tf = require("@tensorflow/tfjs");
const {
  OPTIMIZERS,
  trainBuiltArchitecture,
  trainOptimizerRace,
} = require("../src/app/labs/neural/nn-builder-engine.cjs");

const BASE = {
  layers: [{ units: 8, activation: "tanh", dropout: 0 }],
  epochs: 20,
  batchSize: 16,
  learningRate: 0.08,
  seed: 42,
  sampleCount: 160,
};

test("race trains every optimizer under matched conditions and picks the validation winner", async () => {
  await tf.setBackend("cpu");
  await tf.ready();
  const tensorsBefore = tf.memory().numTensors;
  const events = [];
  const race = await trainOptimizerRace(
    { ...BASE, optimizers: [...OPTIMIZERS] },
    (event) => events.push(event),
  );
  assert.deepEqual(race.results.map((entry) => entry.optimizer), [...OPTIMIZERS]);
  for (const entry of race.results) {
    assert.equal(entry.history.length, entry.stepsExecuted);
    if (!entry.diverged) {
      assert.ok(Number.isFinite(entry.final.validation_loss), `${entry.optimizer} final loss must be finite`);
      assert.ok(entry.final.validation_loss <= entry.history[0].validation_loss + 1e-9, `${entry.optimizer} should not end worse than it started on validation`);
    }
  }
  const finished = race.results.filter((entry) => !entry.diverged);
  const expectedWinner = finished.reduce(
    (best, entry) => (!best || entry.final.validation_loss < best.final.validation_loss ? entry : best),
    null,
  );
  assert.equal(race.winner, expectedWinner?.optimizer ?? null);
  assert.equal(events.filter((event) => event.type === "optimizer-start").length, OPTIMIZERS.length);
  assert.equal(events.filter((event) => event.type === "optimizer-done").length, OPTIMIZERS.length);
  assert.equal(tf.memory().numTensors, tensorsBefore, "every race model and optimizer is disposed");
});

test("race Adam entry reproduces a direct Adam training run exactly (matched conditions)", async () => {
  const direct = await trainBuiltArchitecture({ ...BASE, optimizer: "adam" });
  const race = await trainOptimizerRace({ ...BASE, optimizers: ["sgd", "adam"] });
  const adamEntry = race.results.find((entry) => entry.optimizer === "adam");
  assert.equal(adamEntry.diverged, false);
  assert.equal(
    adamEntry.final.validation_loss,
    direct.history.at(-1).validation_loss,
  );
});

test("custom AdamW learns and disposes its moment state", async () => {
  const tensorsBefore = tf.memory().numTensors;
  const race = await trainOptimizerRace({ ...BASE, epochs: 15, optimizers: ["adamw", "sgd"] });
  const adamw = race.results.find((entry) => entry.optimizer === "adamw");
  assert.equal(adamw.diverged, false);
  assert.ok(adamw.final.validation_loss < adamw.history[0].validation_loss);
  assert.equal(tf.memory().numTensors, tensorsBefore);
});

test("race rejects duplicate, singleton and unknown optimizer lists before training", async () => {
  await assert.rejects(trainOptimizerRace({ ...BASE, optimizers: ["adam", "adam"] }), /distinct optimizers/);
  await assert.rejects(trainOptimizerRace({ ...BASE, optimizers: ["adam"] }), /distinct optimizers/);
  await assert.rejects(trainOptimizerRace({ ...BASE, optimizers: ["adam", "nope"] }), /distinct optimizers/);
});

test("race section is wired through the builder worker with matched-condition labeling", () => {
  const section = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/NeuralBuilderSection.tsx"), "utf8");
  const worker = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/builder.worker.ts"), "utf8");
  assert.match(section, /Race all optimizers/u);
  assert.match(section, /single-seed|matched conditions/u);
  assert.match(section, /trainOptimizerRace|"race"/u);
  assert.match(worker, /trainOptimizerRace/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
