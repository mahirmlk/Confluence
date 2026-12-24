import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = new URL("../../", import.meta.url);
const read = (path) => readFileSync(fileURLToPath(new URL(path, root)), "utf8");

const experimentView = read("src/components/lab/ExperimentView.tsx");
const dispatchStart = experimentView.indexOf("const runLocalForCurrentConfig");
const dispatchEnd = experimentView.indexOf("const startLocalFirstRun", dispatchStart);
const dispatch = experimentView.slice(dispatchStart, dispatchEnd);

test("local dispatch fits the selected dataset for every classifier", () => {
  assert.ok(dispatchStart >= 0 && dispatchEnd > dispatchStart, "dispatch block found");
  const syntheticBranch = dispatch.indexOf("isLocalSyntheticClassificationDataset(datasetName)");
  const gaussianLegacyBranch = dispatch.indexOf('algorithm === "gaussian-nb"');
  assert.ok(syntheticBranch >= 0, "dispatch covers synthetic datasets before the legacy previews");
  assert.ok(gaussianLegacyBranch >= 0 && syntheticBranch < gaussianLegacyBranch, "synthetic branch precedes the blobs-only legacy previews");
  const classificationRun = dispatch.indexOf("runLocalClassificationPreview()");
  assert.ok(classificationRun >= 0 && classificationRun < gaussianLegacyBranch, "selected-dataset classification preview runs before legacy blobs previews");
});

test("data preview bounds expand degenerate axes instead of plotting off-canvas", () => {
  assert.match(experimentView, /boundsFromPoints\(previewPoints\.map/u);
  assert.doesNotMatch(experimentView, /Math\.min\(\.\.\.previewPoints\.map/u);
});

test("point editor fits generated points outside its default window", () => {
  const pointEditor = read("src/components/canvas/PointEditor.tsx");
  assert.match(pointEditor, /boundsFromPoints\(points\.map/u);
  assert.match(pointEditor, /const gridBounds = effectiveBounds;/u);
});

test("generator and PCA previews use degenerate-safe bounds", () => {
  const studio = read("src/components/controls/DataGeneratorStudio.tsx");
  assert.match(studio, /boundsFromPoints\(X\)/u);
  assert.doesNotMatch(studio, /Math\.min\(\.\.\.X\.map/u);
  const pcaExplorer = read("src/components/tools/PCAExplorer.tsx");
  assert.match(pcaExplorer, /boundsFromPoints\(/u);
  assert.doesNotMatch(pcaExplorer, /Math\.min\(\.\.\.embedding\.map/u);
});
