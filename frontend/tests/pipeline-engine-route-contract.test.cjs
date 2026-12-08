const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const sourcePath = path.join(__dirname, "../src/app/labs/pipelines/PipelineLab.tsx");
const source = fs.readFileSync(sourcePath, "utf8");
const studio = fs.readFileSync(path.join(__dirname, "../src/app/datasets/studio.tsx"), "utf8");
const worker = fs.readFileSync(path.join(__dirname, "../public/workers/ml-core.worker.js"), "utf8");
const validator = fs.readFileSync(path.join(__dirname, "../public/workers/classical-ml-workspace-validator.js"), "utf8");
const modeSwitcher = fs.readFileSync(path.join(__dirname, "../src/components/labs/LabModeSwitcher.tsx"), "utf8");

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

test("Pipeline Engineering Learn and Research views preserve state and explain measured outcomes", () => {
  assert.match(source, /useState<LabViewMode>\("learn"\)/u);
  assert.match(source, /<LabModeSwitcher mode=\{viewMode\} onModeChange=\{setViewMode\}/u);
  assert.match(source, /Changing views preserves selected data, controls, and completed results; it does not rerun/u);
  assert.match(source, /What this \{stale \? "previous run" : "run"\} observed/u);
  assert.match(source, /result\.test_metrics\.accuracy/u);
  assert.match(source, /result\.test_metrics\.balanced_accuracy/u);
  assert.match(source, /fit on training rows in standard mode/u);
  assert.match(source, /run configuration and method/u);
  assert.match(source, /result\.nodes\.map\(\(node\) => `\$\{node\.label\}/u);
  assert.match(source, /role="note" aria-label="Evaluation caveat"/u);
  assert.match(modeSwitcher, /role="group" aria-label="Laboratory view mode"/u);
  assert.match(modeSwitcher, /aria-pressed=\{mode === option\}/u);
  assert.match(modeSwitcher, /"learn" \| "research"/u);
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
  assert.match(source, /mappedCsv\.source_format/u);
  assert.match(source, /source_format: result\.dataset\.source_format/u);
  assert.match(worker, /result\.dataset\.source_format = request\.source_format/u);
  assert.match(source, /mappedCsv\.excluded_row_count/u);
  assert.match(source, /Mapped dataset removed; your synthetic pipeline settings were preserved\./u);
  assert.match(source, /result\.dataset \? "The script asks you to select the original local tabular file/u);
  assert.match(worker, /const request = validate\(rawRequest\)/u);
  assert.match(worker, /if \(request\.operation === "uploaded-pipeline"\)/u);
  assert.match(worker, /run_mapped_csv_pipeline_experiment\(/u);
  assert.match(validator, /operation === "uploaded-pipeline"[\s\S]*?rowCount > MAX_SAMPLES[\s\S]*?request\.random_state !== 42/u);
});
