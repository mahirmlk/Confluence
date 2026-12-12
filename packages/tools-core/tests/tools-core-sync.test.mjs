import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["local-python-code.mjs", "local-python-code.d.mts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/tools", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/tools-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./local-python-code"], "./src/local-python-code.mjs");
  assert.match(pkg.scripts.sync, /sync-tools-core/u);
});

test("package generator runs standalone (filtering, caps, explicit declines)", async () => {
  const { generateLocalPythonCode } = await import("../src/local-python-code.mjs");

  const classifier = generateLocalPythonCode({
    algorithm: "logistic-regression", datasetName: "moons",
    hyperparameters: { C: 2.5, max_depth: 8 }, noise: 0.4, nSamples: 160, resolution: 80,
  });
  assert.equal(classifier.supported, true);
  assert.match(classifier.code, /hyperparameters = \{"C": 2\.5\}/u);
  assert.doesNotMatch(classifier.code, /max_depth/u, "foreign parameters are filtered out");
  assert.match(classifier.code, /not held-out performance/u);

  const regression = generateLocalPythonCode({
    algorithm: "ridge", datasetName: "diabetes-full",
    hyperparameters: { alpha: 1.25 }, noise: 4, nSamples: 900, resolution: 60,
  });
  assert.equal(regression.supported, true);
  assert.match(regression.code, /n_samples = 442/u, "diabetes sample count is capped at the dataset size");
  assert.match(regression.code, /noise = 0/u, "synthetic noise is ignored for diabetes");

  const unsupported = generateLocalPythonCode({
    algorithm: "spectral", datasetName: "blobs", hyperparameters: {}, noise: 0.5, nSamples: 100, resolution: 20,
  });
  assert.equal(unsupported.supported, false);
  assert.match(unsupported.reason, /server generator explicitly/u);

  const outOfLimits = generateLocalPythonCode({
    algorithm: "knn", datasetName: "blobs", hyperparameters: {}, noise: 0.5, nSamples: 5000, resolution: 20,
  });
  assert.equal(outOfLimits.supported, false);
  assert.match(outOfLimits.reason, /outside the local export limits/u);
});
