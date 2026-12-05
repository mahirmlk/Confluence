const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const sourcePath = path.join(__dirname, "../src/app/labs/pipelines/PipelineLab.tsx");
const source = fs.readFileSync(sourcePath, "utf8");

test("Pipeline Engineering routes through the catalog-backed local engine contract", () => {
  assert.match(source, /new ComputeEngineRegistry\(\)/u);
  assert.match(source, /new PyodideEngine\(client\)/u);
  assert.match(source, /moduleId:\s*"pipeline-engineering"/u);
  assert.match(source, /preference:\s*"local-only"/u);
  assert.match(source, /registry\.route\(experiment,/u);
  assert.match(source, /route\.engine\.estimate\(experiment\)/u);
  assert.match(source, /route\.engine\.execute\(experiment, controller\.signal\)/u);
  assert.doesNotMatch(source, /client\.runPipeline\(/u);
});

test("Pipeline Engineering preserves cancellation and distinguishes cached replay from a fresh fit", () => {
  assert.match(source, /engineRef\.current\?\.cancel\(runId\)/u);
  assert.match(source, /abortRef\.current\?\.abort\(\)/u);
  assert.match(source, /event\.source === "ReplayEngine"/u);
  assert.match(source, /no new Pyodide scientific computation ran/u);
  assert.match(source, /Replayed from \$\{provenance\.source_run_id/u);
});
