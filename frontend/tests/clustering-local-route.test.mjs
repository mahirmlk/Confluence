import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = new URL("../", import.meta.url);
const read = (path) => readFileSync(fileURLToPath(new URL(path, root)), "utf8");

test("local clustering uses the shared bounded built-in generator and parity transform", () => {
  const worker = read("public/workers/ml-core.worker.js");
  const backend = read("../backend/app/routers/clustering.py");
  const core = read("../packages/ml-core/src/confluence_ml/algorithms/clustering.py");
  const page = (read("src/components/lab/ExperimentView.tsx") + read("src/components/lab/LabShell.tsx") + read("src/components/lab/CompareView.tsx") + read("src/components/lab/NotebookView.tsx") + read("src/components/lab/SetupFolder.tsx") + read("src/components/lab/LabSession.tsx"));
  const canvas = read("src/components/canvas/ClusteringCanvas.tsx");

  for (const dataset of ["blobs", "blobs-3class", "blobs-4class", "moons", "circles", "spirals", "xor", "linearly-separable", "checkerboard", "iris", "wine", "breast-cancer"]) {
    assert.match(worker, new RegExp(`"${dataset}"`, "u"));
  }
  assert.match(worker, /generate_builtin_dataset\(request\["dataset_name"\]/u);
  assert.match(worker, /prepare_clustering_visualization_features\(X\)/u);
  assert.match(backend, /prepare_clustering_visualization_features\(X\)/u);
  assert.match(core, /StandardScaler\(\)\.fit_transform\(values\)/u);
  assert.match(core, /PCA\(n_components=2, random_state=42\)/u);
  assert.match(page, /dataset_name: datasetName as LocalClusteringRequest\["dataset_name"\]/u);
  assert.match(page, /algorithm === "kmeans" && datasetName === "blobs" \? legacyKMeansRequest : clusteringRequest/u);
  assert.match(canvas, /vizMetadata\?\.scaled \? "Scaled Feature 1" : "Feature 1"/u);
  assert.match(canvas, /vizMetadata\?\.scaled \? "Scaled Feature 2" : "Feature 2"/u);
});
