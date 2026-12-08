const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const sourcePath = path.join(__dirname, "../src/app/labs/pipelines/PipelineLab.tsx");
const source = fs.readFileSync(sourcePath, "utf8");
const studio = fs.readFileSync(path.join(__dirname, "../src/app/datasets/studio.tsx"), "utf8");
const worker = fs.readFileSync(path.join(__dirname, "../public/workers/ml-core.worker.js"), "utf8");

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

test("Pipeline Engineering receives an explicit bounded CSV handoff and keeps its synthetic draft unchanged", () => {
  assert.match(studio, /Build a leakage-safe local pipeline/u);
  assert.match(studio, /\/labs\/pipelines\?pipelineCsvHandoff=1/u);
  assert.match(source, /consumeCsvHandoff\(\)/u);
  assert.match(source, /handoffPromiseRef = useRef<Promise<MappedPipelineCsv> \| null>\(null\)/u);
  assert.match(source, /handoffPromiseRef\.current \?\? \(handoffPromiseRef\.current = prepareHandoff\(\)\)/u);
  assert.match(source, /new Worker\(new URL\("\.\.\/\.\.\/datasets\/csv-profile\.worker\.ts"/u);
  assert.match(source, /row_ids: mapped\.map\(\(row\) => `\$\{parsed\.sha256\}:\$\{row\.rowIndex\}`\)/u);
  assert.match(source, /operation: "uploaded-pipeline"/u);
  assert.match(source, /mappedCsv\.source_sha256/u);
  assert.match(source, /mappedCsv\.excluded_row_count/u);
  assert.match(source, /mappedCsv removed; your synthetic pipeline settings were preserved/u);
  assert.match(source, /result\.dataset \? "The script asks you to select the original CSV/u);
  assert.match(worker, /request\.operation === "uploaded-pipeline"[\s\S]*?run_mapped_csv_pipeline_experiment/u);
});
