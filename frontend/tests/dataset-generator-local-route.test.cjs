const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");

test("Data Generator Studio previews through bounded local Python and hands real generated rows into the local workspace", () => {
  const component = read("src/components/controls/DataGeneratorStudio.tsx");
  const page = (read("src/components/lab/ExperimentView.tsx") + read("src/components/lab/LabShell.tsx") + read("src/components/lab/CompareView.tsx") + read("src/components/lab/NotebookView.tsx") + read("src/components/lab/SetupFolder.tsx") + read("src/components/lab/LabSession.tsx"));
  const worker = read("public/workers/ml-core.worker.js");
  const validator = read("public/workers/classical-ml-workspace-validator.js");
  const core = read("../packages/ml-core/src/confluence_ml/datasets/visualization.py");
  const backend = read("../backend/app/algorithms/generators/core.py");

  assert.match(component, /operation: "dataset-generator-preview"/u);
  assert.match(component, /Generate locally/u);
  assert.doesNotMatch(component, /Use server generator|generateDatasetV2/u);
  assert.match(component, /onClick=\{\(\) => void fetchPreview\(\)\}/u);
  assert.match(component, /previewConfigKey === configKey/u);
  assert.doesNotMatch(component, /setTimeout\(fetchPreview/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(validator, /operation === "dataset-generator-preview"[\s\S]*?request\.n_samples > 1_000/u);
  assert.match(worker, /make_interactive_dataset/u);
  assert.match(core, /generator == "swiss-roll"/u);
  assert.match(backend, /from confluence_ml\.datasets\.visualization import make_interactive_dataset/u);
  assert.match(page, /setCustomPoints\(X\.map/u);
  assert.match(page, /setDataSource\("custom"\)/u);
});
