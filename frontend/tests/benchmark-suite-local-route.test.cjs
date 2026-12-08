const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8");

test("Benchmark Suite routes bounded local runs through catalogued Pyodide and retains explicit server fallback", () => {
  const component = read("src/components/compare/BenchmarkSuite.tsx");
  const localHandler = component.slice(component.indexOf("const startBenchmark = useCallback"), component.indexOf("const startServerBenchmark = useCallback"));
  const worker = read("public/workers/ml-core.worker.js");
  const validator = read("public/workers/classical-ml-workspace-validator.js");
  const engine = read("src/lib/compute/experiment-engine.ts");
  const coordinator = read("src/lib/compute/pyodide-run-coordinator.ts");
  const core = read("../packages/ml-core/src/confluence_ml/algorithms/classification.py");
  const catalog = read("../packages/module-registry/index.cjs");

  assert.match(component, /operation: "benchmark-suite"/u);
  assert.match(component, /runLocalExperiment<LocalBenchmarkSuiteResult>/u);
  assert.match(component, /createRunArtifactEnvelope/u);
  assert.match(component, /provenance: output\.artifactProvenance/u);
  assert.match(component, /Export local run JSON/u);
  assert.match(component, /No fit ran/u);
  assert.match(component, /Run legacy FastAPI benchmark/u);
  assert.match(component, /Run in browser \(Pyodide\)/u);
  assert.match(component, /a local failure never switches to the server/u);
  assert.match(component, /catch \(err: unknown\)[\s\S]*?setError\(err instanceof Error/u);
  assert.doesNotMatch(localHandler, /runServerBenchmark|fetch\(/u);
  assert.match(component, /const startServerBenchmark = useCallback\(async \(\) => \{[\s\S]*?setResults\(\[\]\);[\s\S]*?setArtifactContext\(null\);[\s\S]*?await runServerBenchmark/u);
  assert.match(component, /algoScoreCounts\[r\.algorithm\] \+= 1/u);
  assert.match(component, /title=\{r\?\.error/u);
  assert.match(component, /error\?: string \| null/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(validator, /operation === "benchmark-suite"[\s\S]*?request\.n_samples > 400[\s\S]*?work > 600_000_000/u);
  assert.match(worker, /run_classification_benchmark/u);
  assert.match(core, /"peak_memory_kb": None/u);
  assert.match(engine, /"algorithm-race", "benchmark-suite"/u);
  assert.match(coordinator, /artifactProvenance = \{ \.\.\.event\.provenance \}/u);
  assert.match(coordinator, /executionMode = "recorded-replay"/u);
  assert.match(coordinator, /engineId = "ReplayEngine"/u);
  assert.match(catalog, /multi-dataset Benchmark Suite/u);
});
