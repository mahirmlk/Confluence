import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import { guestRunSvg } from "@confluence/storage-core/guest-run-svg";

const workspaceSource = fs.readFileSync(new URL("../src/components/workspace/GuestRunWorkspace.tsx", import.meta.url), "utf8");

const base = {
  schema_version: 1,
  id: "5c2aa40a-b011-4c35-9d6b-489c2200be0f",
  created_at: "2026-12-04T00:00:00.000Z",
  title: "A <saved> run",
  config: { family: "classification", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.1, n_samples: 2, resolution: 2, seed: 42 },
  result: {
    grid: [[0.1, 0.9], [0.2, 0.8]], algorithm: "logistic-regression", cache_hit: false,
    points: { X: [[-1, -1], [1, 1]], y: [0, 1] },
    grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 }, contour_lines: [],
    viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null, feature_names: ["Feature <A>", "Feature B"], class_names: ["Class 0", "Class 1"] },
  },
  provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.27.7", python_version: "3.12", scikit_learn_version: "1.6.1", scikit_image_version: null, numpy_version: "2.2", seed: 42, ml_core_sha256: "a".repeat(64) },
  byte_length: 1,
};

test("SVG renders saved grid values, actual rows, truthful axes and escaped metadata", () => {
  const svg = guestRunSvg(base);
  assert.match(svg, /<svg xmlns="http:\/\/www\.w3\.org\/2000\/svg"/u);
  assert.match(svg, /A &lt;saved&gt; run/u);
  assert.match(svg, /Feature &lt;A&gt; · scaled/u);
  assert.match(svg, /Grid row 1, column 1 · class-1 probability 0\.1/u);
  assert.equal((svg.match(/Grid row \d+, column \d+/gu) ?? []).length, 4);
  assert.equal((svg.match(/<circle cx=/gu) ?? []).length, 2);
  assert.doesNotMatch(svg, /<script|<foreignObject|(?:href|xlink:href)\s*=/iu);
  assert.match(workspaceSource, /Export \$\{run\.title\} visualization as SVG/u);
});

test("multiclass SVG labels encoded class IDs rather than probability", () => {
  const run = structuredClone(base);
  run.config = { ...run.config, dataset_name: "blobs-3class", algorithm: "decision-tree" };
  run.result = { ...run.result, algorithm: "decision-tree", grid: [[0, 1], [2, 2]], points: { X: [[-1, -1], [1, 1]], y: [0, 2] }, viz_metadata: { ...run.result.viz_metadata, class_names: ["A", "B", "C"] } };
  const svg = guestRunSvg(run);
  assert.match(svg, /encoded predicted class/u);
  assert.match(svg, /Grid row 1, column 2 · class 1/u);
  assert.doesNotMatch(svg, /class-1 probability/u);
});

test("embedding and clustering exports use measured coordinates and fitted cluster labels", () => {
  const embedding = structuredClone(base);
  embedding.config = { family: "dim-reduction", algorithm: "pca", dataset_name: "iris", hyperparameters: {}, noise: 0, n_samples: 2, resolution: 60, seed: 42, n_components: 2 };
  embedding.result = { embedding: [[-2, 1], [2, -1]], algorithm: "pca", cache_hit: false, points: { X: [[0, 0], [1, 1]], y: [0, 1] }, info: { explained_variance: [0.7, 0.2], components: [[1, 0], [0, 1]] } };
  const embeddingSvg = guestRunSvg(embedding);
  assert.match(embeddingSvg, /Embedding dimension 1/u);
  assert.match(embeddingSvg, /Input label IDs/u);
  assert.match(embeddingSvg, /-2/u);

  const clustering = structuredClone(base);
  clustering.config = { family: "clustering", algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 2 }, noise: 0.1, n_samples: 2, resolution: 2, seed: 42 };
  clustering.result = { label_grid: [[0, 1], [1, 0]], algorithm: "kmeans", cache_hit: false, points: { X: [[-1, -1], [1, 1]], y: [0, 1] }, metrics: { grid_assignment: "estimator predict()", sample_cluster_labels: [1, 0] }, grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 }, viz_metadata: { original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false, explained_variance_ratio: null, total_variance_explained: null, class_names: ["Class 0", "Class 1"] } };
  const clusteringSvg = guestRunSvg(clustering);
  assert.match(clusteringSvg, /Cluster 0/u);
  assert.match(clusteringSvg, /Cluster 1/u);
  assert.match(clusteringSvg, /fitted cluster Cluster 1/u);

  clustering.config = { ...clustering.config, algorithm: "dbscan", hyperparameters: { eps: 0.5, min_samples: 2 } };
  clustering.result = { ...clustering.result, algorithm: "dbscan", label_grid: [[-1, 0], [0, -1]],
    metrics: { grid_assignment: "5-nearest-neighbor surrogate; DBSCAN noise is treated as a label", sample_cluster_labels: [-1, 0] },
    viz_metadata: { ...clustering.result.viz_metadata, scaled: false, class_names: undefined } };
  const dbscanSvg = guestRunSvg(clustering);
  assert.match(dbscanSvg, /Noise/u);
  assert.match(dbscanSvg, /dbscan assignment grid/u);
  assert.match(dbscanSvg, /noise points are labeled separately/u);
  assert.match(dbscanSvg, /fill="#6b7280"/u);
});
