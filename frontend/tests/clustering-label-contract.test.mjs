import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const canvas = readFileSync(new URL("../src/components/canvas/ClusteringCanvas.tsx", import.meta.url), "utf8");
const page = (readFileSync(new URL("../src/components/lab/ExperimentView.tsx", import.meta.url), "utf8") + readFileSync(new URL("../src/components/lab/LabShell.tsx", import.meta.url), "utf8") + readFileSync(new URL("../src/components/lab/CompareView.tsx", import.meta.url), "utf8") + readFileSync(new URL("../src/components/lab/NotebookView.tsx", import.meta.url), "utf8") + readFileSync(new URL("../src/components/lab/SetupFolder.tsx", import.meta.url), "utf8") + readFileSync(new URL("../src/components/lab/LabSession.tsx", import.meta.url), "utf8"));
const comparison = readFileSync(new URL("../src/components/comparison/ComparisonMode.tsx", import.meta.url), "utf8");

test("cluster points and legend use fitted cluster labels, never source targets", () => {
  assert.match(canvas, /const cluster = sampleClusterLabels\?\.\[i\]/);
  assert.match(canvas, /new Set\(sampleClusterLabels\)/);
  assert.doesNotMatch(canvas, /CLUSTER_COLORS\[y\[i\]/);
  assert.match(page, /sampleClusterLabels=\{Array\.isArray\(result\.metrics\.sample_cluster_labels\)/);
  assert.match(comparison, /sampleClusterLabels=\{Array\.isArray\(slot\.result\.metrics\.sample_cluster_labels\)/);
});

test("noise is rendered neutrally and labeled as noise", () => {
  // Lab theme (§5): noise is a muted cross, never a cluster colour.
  assert.match(canvas, /label < 0 \? "Noise \(×\)"/);
  assert.match(canvas, /theme\.muted/);
  assert.match(canvas, /Noise points are crosses/);
});
