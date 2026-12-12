import test from "node:test";
import assert from "node:assert/strict";
import { createGuestRunSnapshot, guestRunMetricsCsv } from "../../src/lib/workspace/guest-runs.ts";

const provenance = {
  engine: "Pyodide Web Worker",
  pyodide_version: "0.27.7",
  python_version: "3.12.0",
  scikit_learn_version: "1.6.1",
  scikit_image_version: null,
  numpy_version: "2.2.0",
  seed: 42,
  ml_core_sha256: "a".repeat(64),
};

function clusteringRun(metrics = { grid_assignment: "estimator predict()", sample_cluster_labels: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1] }) {
  const n = 10;
  return createGuestRunSnapshot({
    title: "Recorded clusters",
    config: {
      family: "clustering", algorithm: "kmeans", dataset_name: "blobs", hyperparameters: { n_clusters: 2 },
      noise: 0.1, n_samples: n, resolution: 30, seed: 42,
    },
    result: {
      label_grid: Array.from({ length: 30 }, (_, row) => Array.from({ length: 30 }, (_, column) => (row + column) % 2)),
      algorithm: "kmeans", cache_hit: false,
      points: {
        X: Array.from({ length: n }, (_, index) => [index / 10, index / 20]),
        y: Array.from({ length: n }, (_, index) => index % 2),
      },
      metrics,
      grid_bounds: { x_min: -1, x_max: 1, y_min: -1, y_max: 1 },
      viz_metadata: {
        original_features: 2, displayed_dimensions: 2, scaled: true, pca_applied: false,
        explained_variance_ratio: null, total_variance_explained: null,
        class_names: ["Class 0", "Class 1"],
      },
    },
    provenance,
  });
}

test("metrics CSV exports recorded native clustering scores with explicit units", () => {
  const run = clusteringRun({
    grid_assignment: "estimator predict()",
    sample_cluster_labels: [0, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    silhouette: 0.75,
    davies_bouldin: 0.42,
    calinski_harabasz: 18.5,
    inertia: 2.25,
  });

  assert.equal(guestRunMetricsCsv(run), [
    "metric,unit,value",
    "Silhouette coefficient,unitless,0.75",
    "Davies–Bouldin index,unitless,0.42",
    "Calinski–Harabasz index,unitless,18.5",
    "K-Means inertia,squared clustering-space units,2.25",
    "",
  ].join("\n"));
});

test("undefined clustering metrics stay blank instead of becoming zero", () => {
  const csv = guestRunMetricsCsv(clusteringRun());

  assert.match(csv, /^metric,unit,value\nSilhouette coefficient,unitless,\nDavies–Bouldin index,unitless,\nCalinski–Harabasz index,unitless,\nK-Means inertia,squared clustering-space units,\n$/u);
  assert.doesNotMatch(csv, /,0(?:\.0*)?(?:\n|$)/u);
});

test("runs without recorded numerical metrics are explicitly marked unavailable", () => {
  const n = 10;
  const run = createGuestRunSnapshot({
    title: "UMAP without scalar diagnostics",
    config: {
      family: "dim-reduction", algorithm: "umap", dataset_name: "iris", hyperparameters: { n_neighbors: 5 },
      n_components: 2, noise: 0, n_samples: n, resolution: 30, seed: 42,
    },
    result: {
      embedding: Array.from({ length: n }, (_, index) => [index, -index]),
      algorithm: "umap", cache_hit: false,
      points: {
        X: Array.from({ length: n }, (_, index) => [index / 10, index / 20]),
        y: Array.from({ length: n }, (_, index) => index % 3),
      },
      info: {},
    },
    provenance: { ...provenance, seed: 42 },
  });

  assert.equal(guestRunMetricsCsv(run), "metric,unit,value\nNo measured metrics recorded for this run,,\n");
});

test("LDA exports discriminant variance with an algorithm-specific label", () => {
  const n = 150;
  const run = createGuestRunSnapshot({
    title: "LDA diagnostics",
    config: {
      family: "dim-reduction", algorithm: "lda", dataset_name: "iris", hyperparameters: {},
      n_components: 2, noise: 0, n_samples: n, resolution: 30, seed: 42,
    },
    result: {
      embedding: Array.from({ length: n }, (_, index) => [index, index % 7]),
      algorithm: "lda", cache_hit: false,
      points: {
        X: Array.from({ length: n }, (_, index) => [index / 10, index / 20]),
        y: Array.from({ length: n }, (_, index) => index % 3),
      },
      info: { explained_variance: [0.7, 0.25] },
    },
    provenance,
  });

  assert.equal(guestRunMetricsCsv(run), [
    "metric,unit,value",
    "LDA discriminant variance ratio · component 1,proportion,0.7",
    "LDA discriminant variance ratio · component 2,proportion,0.25",
    "",
  ].join("\n"));
});
