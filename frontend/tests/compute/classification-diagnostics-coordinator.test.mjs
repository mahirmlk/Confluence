import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import test from "node:test";

const page = await ((async () => { const parts = await Promise.all([readFile(new URL("../../src/components/lab/ExperimentView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/LabShell.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/CompareView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/NotebookView.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/SetupFolder.tsx", import.meta.url), "utf8"), readFile(new URL("../../src/components/lab/LabSession.tsx", import.meta.url), "utf8")]); return parts.join(""); })());
const engine = await readFile(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
const pyodideOperations = engine.match(/const PYODIDE_OPERATIONS = new Set\(\[([\s\S]*?)\]\);/u)?.[1] ?? "";

function callbackBody(name) {
  const marker = `  const ${name} = useCallback(`;
  const start = page.indexOf(marker);
  assert.notEqual(start, -1, `${name} callback should exist`);
  const next = page.indexOf("\n  const ", start + marker.length);
  return page.slice(start, next === -1 ? page.length : next);
}

test("classification diagnostics use the catalogued local coordinator and fixed worker commands", () => {
  assert.match(page, /const runCataloguedLocal = useCallback[\s\S]*?return getLocalRunCoordinator\(\)\.start<T>\(/u,
    "the shared local entry point should start runs through PyodideRunCoordinator");
  assert.notEqual(pyodideOperations, "", "the Pyodide command allowlist should exist");
  const routes = [
    ["fetchClassMetrics", ["classification-metrics"]],
    ["fetchCV", ["classification-cross-validation"]],
    ["fetchLC", ["classification-learning-curve"]],
    ["fetchLocalPermutationImportance", ["permutation", "uploaded-permutation"]],
    ["fetchLocalCalibration", ["calibration", "uploaded-calibration"]],
    ["fetchLocalFairness", ["fairness", "uploaded-fairness"]],
    ["fetchLocalRobustness", ["robustness", "uploaded-robustness"]],
  ];

  for (const [handler, operations] of routes) {
    const body = callbackBody(handler);
    assert.match(body, /runCataloguedLocal</u, `${handler} should go through supports/estimate/execute`);
    assert.doesNotMatch(body, /\.runExperiment\s*\(/u, `${handler} should not bypass the coordinator`);
    for (const operation of operations) {
      assert.ok(body.includes(`operation: "${operation}"`), `${handler} should retain the ${operation} worker command`);
      assert.match(pyodideOperations, new RegExp(`(?:^|[,\\s])"${operation}"(?:[,\\s]|$)`, "u"),
        `${operation} should be present in PYODIDE_OPERATIONS`);
    }
  }
});

test("diagnostic result writes occur inside the current-generation guard", () => {
  const guardedWrites = [
    ["fetchClassMetrics", "localMetricsGenerationRef", "setClassMetrics"],
    ["fetchCV", "analysisGenerationRef", "setCvResult"],
    ["fetchLC", "analysisGenerationRef", "setLcResult"],
    ["fetchLocalPermutationImportance", "permutationGenerationRef", "setPermutationImportance"],
    ["fetchLocalCalibration", "calibrationGenerationRef", "setCalibrationResult"],
    ["fetchLocalFairness", "fairnessGenerationRef", "setFairnessResult"],
    ["fetchLocalRobustness", "robustnessGenerationRef", "setRobustnessResult"],
  ];
  for (const [handler, generationRef, setter] of guardedWrites) {
    const body = callbackBody(handler);
    assert.match(body, new RegExp(`if \\(generation === ${generationRef}\\.current\\) \\{[^{}]*\\b${setter}\\(`, "u"),
      `${handler} should write ${setter} only inside its current-generation guard`);
  }
});

test("diagnostics with explicit cancel controls invalidate and cancel their active coordinator run", () => {
  for (const [handler, generationRef, cancelName, requestRef] of [
    ["fetchLocalPermutationImportance", "permutationGenerationRef", "cancelLocalPermutationImportance", "permutationRequestRef"],
    ["fetchLocalCalibration", "calibrationGenerationRef", "cancelLocalCalibration", "calibrationRequestRef"],
    ["fetchLocalFairness", "fairnessGenerationRef", "cancelLocalFairness", "fairnessRequestRef"],
    ["fetchLocalRobustness", "robustnessGenerationRef", "cancelLocalRobustness", "robustnessRequestRef"],
  ]) {
    const body = callbackBody(cancelName);
    assert.match(body, new RegExp(`${generationRef}\\.current\\+\\+`, "u"), `${cancelName} should invalidate ${handler}`);
    assert.match(body, new RegExp(`cancelLocalRequest\\(${requestRef}\\.current\\)`, "u"), `${cancelName} should cancel the coordinated run`);
  }
});
