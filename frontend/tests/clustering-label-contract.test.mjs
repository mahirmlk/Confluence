import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const canvas = readFileSync(new URL("../src/components/canvas/ClusteringCanvas.tsx", import.meta.url), "utf8");
const page = readFileSync(new URL("../src/app/app/page.tsx", import.meta.url), "utf8");
const comparison = readFileSync(new URL("../src/components/comparison/ComparisonMode.tsx", import.meta.url), "utf8");

test("cluster points and legend use fitted cluster labels, never source targets", () => {
  assert.match(canvas, /const cluster = sampleClusterLabels\?\.\[i\]/);
  assert.match(canvas, /new Set\(sampleClusterLabels\)/);
  assert.doesNotMatch(canvas, /CLUSTER_COLORS\[y\[i\]/);
  assert.match(page, /sampleClusterLabels=\{Array\.isArray\(result\.metrics\.sample_cluster_labels\)/);
  assert.match(comparison, /sampleClusterLabels=\{Array\.isArray\(slot\.result\.metrics\.sample_cluster_labels\)/);
});

test("noise is rendered neutrally and labeled as noise", () => {
  assert.match(canvas, /label < 0 \? "#6b7280"/);
  assert.match(canvas, /label < 0 \? "Noise"/);
});
