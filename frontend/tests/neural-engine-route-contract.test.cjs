const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const source = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/NeuralLab.tsx"), "utf8");
const workerSource = fs.readFileSync(path.join(__dirname, "../src/app/labs/neural/training.worker.ts"), "utf8");
const engineSource = fs.readFileSync(path.join(__dirname, "../../packages/compute-core/src/experiment-engine.ts"), "utf8");

test("Neural Lab resolves its catalogued TensorFlow engine after a runtime CPU canary", () => {
  assert.match(source, /new TensorFlowEngine\(/u);
  assert.match(source, /const estimateEngine = useMemo\(\(\) => new TensorFlowEngine\(/u);
  assert.match(source, /estimateEngine\.estimate\(experiment\)\.then\(/u);
  assert.match(source, /if \(current\) setComputeEstimate\(estimate\)/u);
  assert.match(source, /await engine\.probeRuntime\(controller\.signal\)/u);
  assert.match(source, /new ComputeEngineRegistry\(\)/u);
  assert.match(source, /moduleId: "neural-network"/u);
  assert.match(source, /tensorflowProbePassed: true/u);
  assert.match(source, /for await \(const workerEvent of engine\.execute\(/u);
  assert.match(source, /abortRef\.current\.abort\(\)/u);
  assert.match(source, /ComputeEstimateNote estimate=\{computeEstimate\}/u);
});

test("TensorFlow worker accepts only the declared run, cancellation, probe, and config fields", () => {
  assert.match(workerSource, /const configKeys = \["hiddenUnits", "epochs", "batchSize", "learningRate", "optimizer", "seed", "sampleCount"\]/u);
  assert.match(workerSource, /Object\.keys\(message\)\.some\(\(key\) => !\["type", "probe_id"\]\.includes\(key\)\)/u);
  assert.match(workerSource, /Object\.keys\(message\)\.some\(\(key\) => !\["type", "run_id", "attempt_id", "request_id"\]\.includes\(key\)\)/u);
  assert.match(workerSource, /!\["type", "run_id", "attempt_id", "request_id", "config"\]\.includes\(key\)/u);
  assert.match(engineSource, /Object\.keys\(data\)\.length === 5/u);
  assert.match(engineSource, /data\.backend === "cpu" && data\.version === "4\.22\.0" && data\.checksum === 14/u);
  assert.match(engineSource, /Object\.keys\(data\)\.length === 3/u);
});
