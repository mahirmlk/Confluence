import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { generateLocalPythonCode } from "@confluence/tools-core/local-python-code";

const here = dirname(fileURLToPath(import.meta.url));

test("local Python export uses the shared seeded classifier and current numeric parameters", () => {
  const output = generateLocalPythonCode({
    algorithm: "logistic-regression", datasetName: "moons", hyperparameters: { C: 2.5, max_depth: 8 }, noise: 0.4, nSamples: 160, resolution: 80,
  });
  assert.equal(output.supported, true);
  assert.match(output.code, /dataset_name = "moons"[\s\S]*generate_builtin_dataset\(dataset_name/u);
  assert.match(output.code, /run_uploaded_classification_visualization\(/u);
  assert.match(output.code, /apply_algorithm_scaling=algorithm in SYNTHETIC_SCALE_SENSITIVE_CLASSIFIERS/u);
  assert.match(output.code, /hyperparameters = \{"C": 2\.5\}/u);
  assert.match(output.code, /not held-out performance/u);
  assert.doesNotMatch(output.code, /max_depth/u);
});

test("local Python export preserves bounded diabetes sampling and ignores synthetic noise", () => {
  const output = generateLocalPythonCode({
    algorithm: "ridge", datasetName: "diabetes-full", hyperparameters: { alpha: 1.25 }, noise: 4, nSamples: 900, resolution: 60,
  });
  assert.equal(output.supported, true);
  assert.match(output.code, /dataset_name = "diabetes-full"[\s\S]*make_regression_dataset\(dataset_name/u);
  assert.match(output.code, /n_samples = 442/u);
  assert.match(output.code, /noise = 0/u);
  assert.match(output.code, /hyperparameters = \{"alpha": 1\.25\}/u);
});

test("local Python export declines unsupported setup and the UI only calls the server by choice", async () => {
  const output = generateLocalPythonCode({
    algorithm: "spectral", datasetName: "blobs", hyperparameters: {}, noise: 0.5, nSamples: 100, resolution: 20,
  });
  assert.equal(output.supported, false);
  const component = await readFile(resolve(here, "../src/components/tools/CodeGenerator.tsx"), "utf8");
  assert.match(component, /setTimeout\(generateLocally, 150\)/u);
  assert.match(component, /onClick=\{\(\) => void fetchServerCode\(\)\}/u);
  assert.doesNotMatch(component, /setTimeout\(fetchServerCode/u);
});
