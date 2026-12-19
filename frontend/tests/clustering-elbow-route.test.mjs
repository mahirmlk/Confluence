import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = new URL("../", import.meta.url);
const read = (path) => readFileSync(fileURLToPath(new URL(path, root)), "utf8");

test("Elbow local mode routes the bounded result through the catalogued Pyodide command", () => {
  const page = (read("src/components/lab/ExperimentView.tsx") + read("src/components/lab/LabShell.tsx") + read("src/components/lab/CompareView.tsx") + read("src/components/lab/NotebookView.tsx") + read("src/components/lab/SetupFolder.tsx") + read("src/components/lab/LabSession.tsx"));
  const fetchElbow = page.slice(page.indexOf("const fetchElbow = useCallback"), page.indexOf("const fetchDecisionPath = useCallback"));
  const worker = read("public/workers/ml-core.worker.js");
  const engine = read("../packages/compute-core/src/experiment-engine.ts");

  assert.match(page, /operation:\s*"clustering-elbow"/u);
  assert.match(page, /localFirstMode/u);
  assert.match(fetchElbow, /if \(localFirstMode\) \{[\s\S]*?return;[\s\S]*?const res = await fetch\(`\$\{API_URL\}\/api\/clustering\/elbow`/u);
  assert.match(page, /Use server/u);
  assert.match(page, /function isValidElbowSeries[\s\S]*?item === expectedK\[index\][\s\S]*?Number\.isFinite\(item\) && item >= 0[\s\S]*?Number\.isFinite\(item\) && item >= -1 && item <= 1/u);
  assert.match(fetchElbow, /if \(!res\.ok\)[\s\S]*?if \(!isValidElbowSeries\(data\)\)[\s\S]*?if \(generation === analysisGenerationRef\.current\)\s*\{\s*setElbowResult\(data\)/u);
  assert.match(fetchElbow, /catch \(err\)[\s\S]*?setAnalysisProgress\("Legacy FastAPI elbow analysis failed\."\)[\s\S]*?setAnalysisError/u);
  assert.match(fetchElbow, /const controller = new AbortController\(\)[\s\S]*?signal: controller\.signal/u);
  assert.match(page, /if \(activePanel !== "elbow"\) \{\s*elbowAbortRef\.current\?\.abort\(\)/u);
  assert.match(page, /const runCataloguedLocal[\s\S]*?elbowAbortRef\.current\?\.abort\(\)/u);
  assert.match(page, /previousPreviewConfigKeyRef\.current = previewConfigKey;[\s\S]*?elbowAbortRef\.current\?\.abort\(\)/u);
  assert.match(page, /previousPreviewConfigKeyRef\.current = previewConfigKey;[\s\S]*?legacyMetricsControllerRef\.current\?\.abort\(\)[\s\S]*?elbowAbortRef\.current\?\.abort\(\)[\s\S]*?legacyAnalysisControllerRef\.current\?\.abort\(\)[\s\S]*?if \(replayAutoFetchKeyRef\.current === previewConfigKey\) return/u);
  assert.match(page, /silhouettes\.some\(\(value\) => !Number\.isFinite\(value\) \|\| value < -1 \|\| value > 1\)/u);
  assert.match(worker, /operation === "clustering-elbow"/u);
  assert.match(worker, /compute_clustering_elbow/u);
  assert.match(worker, /worstCaseFitOperations > 150_000_000/u);
  assert.match(engine, /"clustering-elbow"/u);
});
