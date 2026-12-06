const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");

test("Benchmark Suite routes bounded local runs through catalogued Pyodide and retains explicit server fallback", () => {
  const component = read("src/components/compare/BenchmarkSuite.tsx");
  const worker = read("public/workers/ml-core.worker.js");
  const engine = read("src/lib/compute/experiment-engine.ts");
  const core = read("../packages/ml-core/src/confluence_ml/algorithms/classification.py");
  const catalog = read("../packages/module-registry/index.cjs");

  assert.match(component, /operation: "benchmark-suite"/u);
  assert.match(component, /runLocalExperiment<LocalBenchmarkSuiteResult>/u);
  assert.match(component, /Use server benchmark/u);
  assert.match(component, /algoScoreCounts\[r\.algorithm\] \+= 1/u);
  assert.match(component, /title=\{r\?\.error/u);
  assert.match(component, /error\?: string \| null/u);
  assert.match(worker, /request\.n_samples > 400/u);
  assert.match(worker, /work > 600_000_000/u);
  assert.match(worker, /run_classification_benchmark/u);
  assert.match(core, /"peak_memory_kb": None/u);
  assert.match(engine, /"algorithm-race", "benchmark-suite"/u);
  assert.match(catalog, /multi-dataset Benchmark Suite/u);
});
