import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = new URL("../", import.meta.url);
const read = (path) => readFileSync(fileURLToPath(new URL(path, root)), "utf8");

test("Elbow local mode routes the bounded result through the catalogued Pyodide command", () => {
  const page = read("src/app/app/page.tsx");
  const worker = read("public/workers/ml-core.worker.js");
  const engine = read("src/lib/compute/experiment-engine.ts");

  assert.match(page, /operation:\s*"clustering-elbow"/u);
  assert.match(page, /localFirstMode/u);
  assert.match(page, /silhouettes\.some\(\(value\) => !Number\.isFinite\(value\) \|\| value < -1 \|\| value > 1\)/u);
  assert.match(worker, /operation === "clustering-elbow"/u);
  assert.match(worker, /compute_clustering_elbow/u);
  assert.match(worker, /worstCaseFitOperations > 150_000_000/u);
  assert.match(engine, /"clustering-elbow"/u);
});
