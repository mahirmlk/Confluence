import assert from "node:assert/strict";
import test from "node:test";
import { ComputeEngineRegistry, JavaScriptEngine, PyodideEngine, SandboxAgentEngine, TensorFlowEngine } from "@confluence/compute-core/experiment-engine";
import { LocalMlWorkerClient } from "@confluence/compute-core/local-ml";
import { LAB_MODULES, validateLabConfig } from "@confluence/module-registry";

const ready = {
  javascript: true,
  worker: true,
  webAssembly: true,
  pyodideProbePassed: true,
};

const experiment = (overrides = {}) => ({
  moduleId: "logistic-regression",
  runId: "run-engine-contract",
  attemptId: "attempt-engine-contract",
  request: { algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.5, n_samples: 240, resolution: 60 },
  preference: "local-only",
  ...overrides,
});

test("catalogued dedicated-worker routes expose executable versioned config schemas", () => {
  const schemaModules = [
    "agent-workflow", "agent-evaluation",
    "neural-network",
    "pipeline-engineering", "logistic-regression",
    "generative-diffusion", "flow-matching", "vectors", "matrices", "matrix-svd", "info-theory", "bayes", "chain-rule", "discrete-probability", "derivatives", "span-bases", "sampling-statistics", "optimization", "multivariable-calculus", "mutual-information", "forecasting", "reinforcement-learning",
    "retrieval", "text-generation", "computer-vision", "inference-efficiency",
  ];
  for (const moduleId of schemaModules) {
    const module = LAB_MODULES.find((entry) => entry.id === moduleId);
    assert.ok(module, `${moduleId} should exist in the lab catalog`);
    assert.equal(module.capabilities.configSchemaVersion, 1);
    assert.ok(module.capabilities.configSchema, `${moduleId} should publish its executable schema`);
  }

  assert.deepEqual(validateLabConfig("vectors", 1, { vectorA: [3, 4], vectorB: [4, 0] }), { valid: true, version: 1 });
  assert.deepEqual(validateLabConfig("matrices", 1, { matrix: [[2, 1], [1, 2]], vector: [1, 3] }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("matrices", 1, { matrix: [[3.5, 1], [1, 2]], vector: [1, 3] }).valid, false);
  assert.equal(validateLabConfig("matrices", 1, { matrix: [[2, 1], [1, 2]], vector: [1, 3], executable: "run()" }).valid, false);
  assert.deepEqual(validateLabConfig("matrix-svd", 1, { matrix: [[2, 0], [0, 0.5]] }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("matrix-svd", 1, { matrix: [[3.5, 0], [0, 1]] }).valid, false);
  assert.equal(validateLabConfig("matrix-svd", 1, { matrix: [[2, 0], [0, 0.5]], executable: "run()" }).valid, false);
  assert.deepEqual(validateLabConfig("info-theory", 1, { p: [6, 2, 1, 1], q: [1, 2, 3, 4] }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("info-theory", 1, { p: [0, 0, 0, 0], q: [1, 2, 3, 4] }).valid, false);
  assert.equal(validateLabConfig("info-theory", 1, { p: [11, 0, 0, 0], q: [1, 2, 3, 4] }).valid, false);
  assert.deepEqual(validateLabConfig("bayes", 1, { prevalence: 0.01, sensitivity: 0.99, specificity: 0.95 }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("bayes", 1, { prevalence: 0, sensitivity: 0.99, specificity: 0.95 }).valid, false);
  assert.equal(validateLabConfig("bayes", 1, { prevalence: 0.01, sensitivity: 1.5, specificity: 0.95 }).valid, false);
  assert.deepEqual(validateLabConfig("chain-rule", 1, { x: 2, w: 3, b: 1, target: 4, lr: 0.1, activation: "identity" }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("chain-rule", 1, { x: 2, w: 3, b: 1, target: 4, lr: 0.1, activation: "gelu" }).valid, false);
  assert.equal(validateLabConfig("chain-rule", 1, { x: 6, w: 3, b: 1, target: 4, lr: 0.1, activation: "relu" }).valid, false);
  assert.deepEqual(validateLabConfig("discrete-probability", 1, { n: 10, p: 0.3, k: 5 }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("discrete-probability", 1, { n: 10, p: 0.3, k: 11 }).valid, false);
  assert.equal(validateLabConfig("discrete-probability", 1, { n: 31, p: 0.3, k: 5 }).valid, false);
  assert.deepEqual(validateLabConfig("derivatives", 1, { a: -1, b: 0, c: 3, d: 0, x: 0.5 }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("derivatives", 1, { a: -1, b: 0, c: 3, d: 0, x: 3.5 }).valid, false);
  assert.equal(validateLabConfig("derivatives", 1, { a: -1, b: 0, c: 3, d: 0, x: 0.5, executable: "run()" }).valid, false);
  assert.deepEqual(validateLabConfig("span-bases", 1, { a: [2, 0], b: [1, 1], alpha: 1.5, beta: -0.5, target: [3, 1] }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("span-bases", 1, { a: [2, 0], b: [1, 1], alpha: 3.5, beta: -0.5, target: [3, 1] }).valid, false);
  assert.equal(validateLabConfig("span-bases", 1, { a: [2, 0], b: [1, 1], alpha: 1.5, beta: -0.5, target: [3, 1], executable: "run()" }).valid, false);
  assert.deepEqual(validateLabConfig("sampling-statistics", 1, { mean: 0, stdDev: 2, sampleSize: 25, seed: 42 }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("sampling-statistics", 1, { mean: 0, stdDev: 2, sampleSize: 1, seed: 42 }).valid, false);
  assert.equal(validateLabConfig("sampling-statistics", 1, { mean: 0, stdDev: 0, sampleSize: 25, seed: 42 }).valid, false);
  assert.deepEqual(validateLabConfig("optimization", 1, { a: 9, b: 0.5, startX: 2.5, startY: 2.5, method: "adam", lr: 0.3, steps: 60 }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("optimization", 1, { a: 9, b: 0.5, startX: 2.5, startY: 2.5, method: "rmsprop", lr: 0.3, steps: 60 }).valid, false);
  assert.equal(validateLabConfig("optimization", 1, { a: 9, b: 0.5, startX: 2.5, startY: 2.5, method: "gd", lr: 0.3, steps: 201 }).valid, false);
  assert.deepEqual(validateLabConfig("multivariable-calculus", 1, { a: 1, b: 0, c: 1, d: -2, e: -2, x: 0, y: 0, thetaDeg: 0 }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("multivariable-calculus", 1, { a: 1, b: 0, c: 1, d: -2, e: -2, x: 0, y: 0, thetaDeg: 361 }).valid, false);
  assert.equal(validateLabConfig("multivariable-calculus", 1, { a: 4, b: 0, c: 1, d: -2, e: -2, x: 0, y: 0, thetaDeg: 0 }).valid, false);
  assert.deepEqual(validateLabConfig("mutual-information", 1, { joint: [[6, 1, 0.5], [1, 6, 1], [0.5, 1, 6]] }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("mutual-information", 1, { joint: [[0, 0, 0], [0, 0, 0], [0, 0, 0]] }).valid, false);
  assert.equal(validateLabConfig("mutual-information", 1, { joint: [[11, 0, 0], [0, 1, 0], [0, 0, 1]] }).valid, false);
  assert.deepEqual(validateLabConfig("flow-matching", 1, { options: { targetId: "two-blobs", particleCount: 256, steps: 24, method: "midpoint", seed: 42 } }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("flow-matching", 1, { options: { targetId: "two-blobs", particleCount: 256, steps: 24, method: "rk4", seed: 42 } }).valid, false);
  assert.equal(validateLabConfig("flow-matching", 1, { options: { targetId: "two-blobs", particleCount: 16, steps: 24, method: "euler", seed: 42 } }).valid, false);
  assert.deepEqual(validateLabConfig("agent-workflow", 1, { query: "find evidence" }), { valid: true, version: 1 });
  assert.deepEqual(validateLabConfig("agent-evaluation", 1, {}), { valid: true, version: 1 });
  assert.deepEqual(validateLabConfig("neural-network", 1, { config: {
    hiddenUnits: 4, epochs: 120, batchSize: 16, learningRate: 0.03, optimizer: "adam", seed: 42, sampleCount: 240,
  } }), { valid: true, version: 1 });
  assert.equal(validateLabConfig("neural-network", 1, { config: {
    hiddenUnits: 17, epochs: 120, batchSize: 16, learningRate: 0.03, optimizer: "adam", seed: 42, sampleCount: 240,
  } }).valid, false);
  assert.equal(validateLabConfig("agent-workflow", 1, { query: " " }).valid, false);
  assert.equal(validateLabConfig("agent-evaluation", 1, { query: "unexpected" }).valid, false);
  const pipeline = {
    operation: "pipeline", dataset_kind: "signal", n_samples: 320, n_features: 24,
    scaler: "standard", select_features: 8, pca_components: 0,
    classifier: "logistic-regression", hyperparameters: { C: 1 }, leakage: false, random_state: 42,
  };
  assert.equal(validateLabConfig("pipeline-engineering", 1, pipeline).valid, true);
  assert.equal(validateLabConfig("pipeline-engineering", 1, { ...pipeline, random_state: 0 }).valid, false);
  assert.equal(validateLabConfig("pipeline-engineering", 1, { ...pipeline, classifier: "logistic-regression", hyperparameters: { max_iter: 100 } }).valid, false);
  const logistic = { algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, noise: 0.5, n_samples: 240, resolution: 60 };
  assert.equal(validateLabConfig("logistic-regression", 1, logistic).valid, true);
  assert.equal(validateLabConfig("logistic-regression", 1, { ...logistic, resolution: 121 }).valid, false);
  const gridworld = {
    operation: "train", algorithm: "q-learning",
    config: { width: 5, height: 5, start: 20, goal: 4, obstacles: [7, 12, 17], slipProbability: 0.1, stepReward: -0.04, goalReward: 1, discount: 0.95 },
    options: { interactionBudget: 1000, alpha: 0.2, epsilon: 0.1, maxEpisodeSteps: 50, seed: 42 },
  };
  assert.equal(validateLabConfig("reinforcement-learning", 1, gridworld).valid, true);
  assert.equal(validateLabConfig("reinforcement-learning", 1, { ...gridworld, config: { ...gridworld.config, goal: 25 } }).valid, false);
  assert.equal(validateLabConfig("reinforcement-learning", 1, { ...gridworld, config: { ...gridworld.config, obstacles: [7, 12, 4] } }).valid, false);
  assert.equal(validateLabConfig("reinforcement-learning", 1, { ...gridworld, config: { ...gridworld.config, goal: 20 } }).valid, false);
  assert.equal(validateLabConfig("reinforcement-learning", 1, { ...gridworld, config: { ...gridworld.config, obstacles: [7, 12, 20] } }).valid, false);
  assert.equal(validateLabConfig("reinforcement-learning", 1, { ...gridworld, config: { ...gridworld.config, obstacles: [7, 12, 12] } }).valid, false);
  assert.equal(validateLabConfig("vectors", 1, { vectorA: [3, 4], vectorB: [4, 0], executable: "run()" }).valid, false);
  assert.equal(validateLabConfig("vectors", 1, { vectorA: [3, Number.NaN], vectorB: [4, 0] }).valid, false);
  assert.equal(validateLabConfig("vectors", 2, { vectorA: [3, 4], vectorB: [4, 0] }).valid, false);
  assert.equal(validateLabConfig("logistic-regression", 1, {}).valid, false);
});

test("Pyodide engine support is catalogued, probe-gated, and fixed-command only", async () => {
  const engine = new PyodideEngine(new LocalMlWorkerClient());
  assert.equal((await engine.supports(experiment(), ready)).supported, true);
  assert.equal((await engine.supports(experiment(), { ...ready, pyodideProbePassed: false })).status, "unverified");
  assert.equal((await engine.supports(experiment({ preference: "hosted" }), ready)).supported, false);
  assert.equal((await engine.supports(experiment({ moduleId: "neural-network" }), ready)).supported, false);
  assert.equal((await engine.supports(experiment({ request: { operation: "arbitrary-python" } }), ready)).supported, false);
  assert.equal((await engine.supports(experiment({ request: { algorithm: "logistic-regression" } }), ready)).supported, false, "catalogued executable schemas reject incomplete local requests");
  const workspaceRequests = [
    { operation: "clustering-elbow", algorithm: "kmeans", dataset_name: "blobs", hyperparameters: {}, noise: 0.5, n_samples: 240, k_min: 2, k_max: 4 },
    { operation: "decision-path", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, point: [0, 0], noise: 0.5, n_samples: 240 },
    { operation: "prediction-explanation", algorithm: "logistic-regression", dataset_name: "blobs", hyperparameters: { C: 1 }, point: [0, 0], noise: 0.5, n_samples: 240 },
    { operation: "algorithm-race", dataset_name: "blobs", algorithms: ["logistic-regression", "decision-tree"], noise: 0.5, n_samples: 240, resolution: 24 },
  ];
  for (const request of workspaceRequests) {
    assert.equal((await engine.supports(experiment({ moduleId: "classical-ml-workspace", request }), ready)).supported, true, `${request.operation} accepts a complete catalogued request`);
  }
  for (const request of ["clustering-elbow", "decision-path", "prediction-explanation", "algorithm-race"]) {
    assert.equal((await engine.supports(experiment({ moduleId: "classical-ml-workspace", request: { operation: request } }), ready)).supported, false, `${request} rejects an incomplete request`);
  }
  assert.equal((await engine.supports(experiment({ request: { operation: "unreviewed-elbow" } }), ready)).supported, false);
});

test("Pyodide estimate reports catalog bounds without inventing time or memory", async () => {
  const engine = new PyodideEngine(new LocalMlWorkerClient());
  const estimate = await engine.estimate(experiment());
  assert.equal(estimate.status, "not-measured");
  assert.equal(estimate.wallClockMs, null);
  assert.equal(estimate.peakMemoryBytes, null);
  assert.ok(Object.keys(estimate.resourceLimits).length > 0);
  assert.match(estimate.explanation, /Exact command limits are checked in the worker/u);
});

test("local compute bounds are presented accessibly without implying a measured device benchmark", async () => {
  const read = async (path) => (await import("node:fs/promises")).readFile(new URL(path, import.meta.url), "utf8");
  const note = await read("../../src/components/compute/ComputeEstimateNote.tsx");
  assert.match(note, /aria-label="Local compute bounds"/u);
  assert.match(note, /Declared input and work limits/u);
  assert.match(note, /Device-specific run time and peak memory are not measured/u);
  const app = await ((await Promise.all([read("../../src/components/lab/ExperimentView.tsx"), read("../../src/components/lab/LabShell.tsx"), read("../../src/components/lab/CompareView.tsx"), read("../../src/components/lab/NotebookView.tsx"), read("../../src/components/lab/SetupFolder.tsx"), read("../../src/components/lab/LabSession.tsx")])).join(""));
  assert.match(app, /<ComputeEstimateNote estimate=\{localComputeEstimate\}/u);
  const coordinator = await read("../../../packages/compute-core/src/pyodide-run-coordinator.ts");
  assert.match(coordinator, /onEstimate\?\.\(estimate\)/u);
  assert.match(coordinator, /Declared input\/work limits/u);
  for (const path of [
    "../../src/app/labs/neural/NeuralLab.tsx",
    "../../src/app/labs/pipelines/PipelineLab.tsx",
    "../../src/app/labs/reinforcement/page.tsx",
    "../../src/app/labs/text-generation/TextGenerationLab.tsx",
    "../../src/components/retrieval/RetrievalLab.tsx",
    "../../src/components/agents/AgentWorkflowLab.tsx",
    "../../src/components/agents/AgentEvaluationLab.tsx",
    "../../src/components/math/VectorsLesson.tsx",
    "../../src/app/labs/generative/GenerativeDiffusionLab.tsx",
    "../../src/app/labs/vision/VisionLab.tsx",
    "../../src/app/labs/ml/logistic-regression/LogisticRegressionLesson.tsx",
    "../../src/components/controls/RecommendPanel.tsx",
    "../../src/components/training/TrainingPlayground.tsx",
    "../../src/components/streaming/StreamingViz.tsx",
    "../../src/components/training/WrongPredictionExplorer.tsx",
    "../../src/components/explain/TreeBuilder.tsx",
  ]) {
    assert.match(await read(path), /<ComputeEstimateNote estimate=\{computeEstimate\}/u, `${path} should render the shared bounds notice`);
  }
  const recommendations = await read("../../src/components/controls/RecommendPanel.tsx");
  assert.match(recommendations, /setMessage, undefined, setComputeEstimate/u, "local recommendation analysis should publish its declared estimate");
  const forecasting = await read("../../src/app/labs/forecasting/ForecastLab.tsx");
  assert.match(forecasting, /<ComputeEstimateNote estimate=\{forecastEstimate\}/u);
});

test("engine routing follows the catalog and never falls back to hosted scientific compute", async () => {
  const client = new LocalMlWorkerClient();
  const pyodide = new PyodideEngine(client);
  const engines = new ComputeEngineRegistry();
  engines.register(pyodide);
  assert.equal((await engines.route(experiment(), ready)).engine, pyodide);
  const neuralRoute = await engines.route(experiment({ moduleId: "neural-network" }), ready);
  assert.equal(neuralRoute.engine, null);
  assert.match(neuralRoute.support.reason, /TensorFlowEngine/u);
  assert.throws(() => engines.register({ ...pyodide, id: "RemoteGPUEngine" }), /outside the local scientific compute registry/u);
  assert.throws(() => engines.register({ ...pyodide, id: "HostedAIEngine" }), /outside the local scientific compute registry/u);
});

test("TensorFlow engine support and estimate follow the catalog and CPU canary", async () => {
  const neuralExperiment = (overrides = {}) => experiment({
    moduleId: "neural-network",
    request: { config: { hiddenUnits: 4, epochs: 120, batchSize: 16, learningRate: 0.03, optimizer: "adam", seed: 42, sampleCount: 240 } },
    ...overrides,
  });
  const neural = neuralExperiment();
  const engine = new TensorFlowEngine(() => { throw new Error("worker factory should not run in route resolution"); });
  const tensorflowReady = { ...ready, tensorflowProbePassed: true };
  assert.equal((await engine.supports(neural, tensorflowReady)).supported, true);
  assert.equal((await engine.supports(neural, ready)).status, "unverified");
  assert.equal((await engine.supports(neuralExperiment({ preference: "hosted-ai" }), tensorflowReady)).supported, false);
  assert.equal((await engine.supports(neuralExperiment({ request: { config: {}, source: "remote" } }), tensorflowReady)).supported, false);
  assert.equal((await engine.supports(neuralExperiment({ request: { config: { ...neural.request.config, unknown: true } } }), tensorflowReady)).supported, false);
  const estimate = await engine.estimate(neural);
  assert.equal(estimate.status, "not-measured");
  assert.equal(estimate.wallClockMs, null);
  assert.equal(estimate.peakMemoryBytes, null);
  assert.ok(Object.keys(estimate.resourceLimits).length > 0);
  const registry = new ComputeEngineRegistry();
  registry.register(engine);
  assert.equal((await registry.route(neural, tensorflowReady)).engine, engine);
});

test("sandbox engine is restricted to catalogued agent requests and worker capability", async () => {
  const engine = new SandboxAgentEngine({
    "agent-workflow": () => { throw new Error("support does not construct a worker"); },
    "agent-evaluation": () => { throw new Error("support does not construct a worker"); },
  });
  const workflow = experiment({ moduleId: "agent-workflow", request: { query: "Explain workflow traces" } });
  assert.equal((await engine.supports(workflow, ready)).supported, true);
  assert.equal((await engine.supports({ ...workflow, request: { query: "x", command: "execute" } }, ready)).supported, false);
  assert.equal((await engine.supports({ ...workflow, request: { query: " " } }, ready)).supported, false);
  assert.equal((await engine.supports(experiment({ moduleId: "agent-evaluation", request: {} }), ready)).supported, true);
  assert.equal((await engine.supports(experiment({ moduleId: "agent-evaluation", request: { extra: true } }), ready)).supported, false);
  assert.equal((await engine.supports({ ...workflow, preference: "hosted-ai" }, ready)).supported, false);
  assert.equal((await engine.supports(workflow, { ...ready, worker: false })).status, "unavailable");
  assert.equal((await engine.supports(experiment({ moduleId: "agent-guardrails", request: {} }), ready)).supported, false);
  const estimate = await engine.estimate(workflow);
  assert.equal(estimate.status, "not-measured");
  assert.equal(estimate.wallClockMs, null);
  assert.equal(estimate.peakMemoryBytes, null);
  assert.deepEqual(estimate.resourceLimits, { inputChars: { max: 180 }, steps: { max: 8 }, depth: { max: 4 }, iterations: { max: 1 }, durationMs: { max: 500 }, traceBytes: { max: 24000 } });
});

test("sandbox cancellation terminates its worker and rejects the active attempt", async () => {
  let worker;
  class StubWorker {
    onmessage = null;
    onerror = null;
    onmessageerror = null;
    terminated = false;
    postMessage(message) {
      this.request = message;
      queueMicrotask(() => {
        this.onmessage?.({ data: this.event(1, "queued", { message: "accepted" }) });
        this.onmessage?.({ data: this.event(2, "started") });
      });
    }
    event(sequence, type, fields = {}) {
      return {
        schema_version: 1,
        protocol_version: 3,
        run_id: this.request.runId,
        attempt_id: this.request.attemptId,
        request_id: this.request.requestId,
        sequence,
        timestamp: new Date(Date.UTC(2026, 0, 1, 0, 0, sequence)).toISOString(),
        source: "JavaScript Web Worker",
        type,
        ...fields,
      };
    }
    terminate() { this.terminated = true; }
  }
  worker = new StubWorker();
  const engine = new SandboxAgentEngine({
    "agent-workflow": () => worker,
    "agent-evaluation": () => worker,
  });
  const controller = new AbortController();
  const iterator = engine.execute(experiment({ moduleId: "agent-workflow", runId: "run-sandbox-cancel", request: { query: "bounded query" } }), controller.signal)[Symbol.asyncIterator]();
  assert.equal((await iterator.next()).value.type, "queued");
  assert.equal((await iterator.next()).value.type, "started");
  const active = iterator.next();
  controller.abort();
  await assert.rejects(active, { name: "AbortError" });
  assert.equal(worker.terminated, true);
});

test("JavaScript engine accepts only the catalogued bounded module schemas", async () => {
  const noWorker = () => { throw new Error("support does not construct a worker"); };
  const engine = new JavaScriptEngine({ "generative-diffusion": noWorker });
  const diffusion = experiment({
    moduleId: "generative-diffusion",
    request: { options: { steps: 64, betaStart: 0.02, betaEnd: 0.2, sampleCount: 256, seed: 42 } },
  });
  assert.equal((await engine.supports(diffusion, ready)).supported, true);
  assert.equal((await engine.supports({ ...diffusion, request: { ...diffusion.request, executable: "code" } }, ready)).supported, false);
  assert.equal((await engine.supports({ ...diffusion, request: { options: { ...diffusion.request.options, sampleCount: 513 } } }, ready)).supported, false);
  assert.equal((await engine.supports({ ...diffusion, preference: "hosted-ai" }, ready)).supported, false);
  assert.equal((await engine.supports(diffusion, { ...ready, worker: false })).status, "unavailable");
  assert.equal((await engine.supports(experiment({ moduleId: "vectors", request: {} }), ready)).supported, false);
  const vectorEngine = new JavaScriptEngine({ vectors: noWorker });
  const vectors = experiment({ moduleId: "vectors", request: { vectorA: [3, 4], vectorB: [4, 0] } });
  assert.equal((await vectorEngine.supports(vectors, ready)).supported, true);
  assert.equal((await vectorEngine.supports({ ...vectors, request: { ...vectors.request, executable: "code" } }, ready)).supported, false);
  assert.equal((await vectorEngine.supports({ ...vectors, request: { vectorA: [3, 4, 0], vectorB: [4, 0] } }, ready)).supported, false);
  assert.equal((await vectorEngine.supports({ ...vectors, request: { vectorA: [3, Number.NaN], vectorB: [4, 0] } }, ready)).supported, false);
  assert.equal((await vectorEngine.supports({ ...vectors, request: { vectorA: [3, 5.01], vectorB: [4, 0] } }, ready)).supported, false);
  const estimate = await engine.estimate(diffusion);
  assert.equal(estimate.status, "not-measured");
  assert.equal(estimate.wallClockMs, null);
  assert.equal(estimate.peakMemoryBytes, null);
  assert.deepEqual(estimate.resourceLimits, { diffusionSteps: { min: 8, max: 100 }, samples: { min: 64, max: 512 }, seed: { min: 0, max: 2147483647 } });

  const forecastEngine = new JavaScriptEngine({ forecasting: noWorker });
  const forecastConfig = { length: 96, period: 12, trainingFraction: 0.75, seed: 42, level: 18, trendPerStep: 0.11, seasonalAmplitude: 3.5, noiseStd: 0.75 };
  const forecast = experiment({ moduleId: "forecasting", request: { operation: "forecast", config: forecastConfig } });
  assert.equal((await forecastEngine.supports(forecast, ready)).supported, true);
  assert.equal((await forecastEngine.supports({ ...forecast, preference: "hosted-ai" }, ready)).supported, false);
  assert.equal((await forecastEngine.supports({ ...forecast, request: { operation: "forecast", config: { ...forecastConfig, length: 241 } } }, ready)).supported, false);
  assert.equal((await forecastEngine.supports({ ...forecast, request: { ...forecast.request, code: "run()" } }, ready)).supported, false);
  const anomaly = experiment({ moduleId: "forecasting", request: { operation: "anomaly", config: forecastConfig, series: Array(96).fill(0), threshold: 4, impulseMagnitude: 12 } });
  assert.equal((await forecastEngine.supports(anomaly, ready)).supported, true);
  assert.equal((await forecastEngine.supports({ ...anomaly, request: { ...anomaly.request, series: Array(96).fill(Number.NaN) } }, ready)).supported, false);
  const forecastEstimate = await forecastEngine.estimate(forecast);
  assert.equal(forecastEstimate.status, "not-measured");
  assert.equal(forecastEstimate.wallClockMs, null);
  assert.equal(forecastEstimate.peakMemoryBytes, null);

  const rlEngine = new JavaScriptEngine({ "reinforcement-learning": noWorker });
  const grid = { width: 5, height: 5, start: 20, goal: 4, obstacles: [7, 12, 17], slipProbability: 0, stepReward: -0.04, goalReward: 1, discount: 0.95 };
  const training = experiment({ moduleId: "reinforcement-learning", request: {
    operation: "train", config: grid, algorithm: "q-learning",
    options: { seed: 41, interactionBudget: 5000, alpha: 0.25, epsilon: 0.15, maxEpisodeSteps: 100 },
  } });
  assert.equal((await rlEngine.supports(training, ready)).supported, true);
  assert.equal((await rlEngine.supports({ ...training, request: { ...training.request, executable: "code" } }, ready)).supported, false);
  assert.equal((await rlEngine.supports({ ...training, request: { ...training.request, config: { ...grid, obstacles: [20] } } }, ready)).supported, false);
  assert.equal((await rlEngine.supports({ ...training, request: { ...training.request, options: { ...training.request.options, interactionBudget: 50001 } } }, ready)).supported, false);
  const comparison = experiment({ moduleId: "reinforcement-learning", request: {
    operation: "compare", config: grid,
    options: { seeds: [41, 42, 43, 44], interactionBudget: 5000, alpha: 0.25, epsilon: 0.15, evaluationEpisodes: 30, maxEpisodeSteps: 100 },
  } });
  assert.equal((await rlEngine.supports(comparison, ready)).supported, true);
  assert.equal((await rlEngine.supports({ ...comparison, request: { ...comparison.request, options: { ...comparison.request.options, seeds: [41, 41, 42, 43] } } }, ready)).supported, false);
  const rlEstimate = await rlEngine.estimate(training);
  assert.equal(rlEstimate.status, "not-measured");
  assert.equal(rlEstimate.wallClockMs, null);
  assert.equal(rlEstimate.peakMemoryBytes, null);
  assert.deepEqual(rlEstimate.resourceLimits.comparisonSeeds, 4);

  const samplingEngine = new JavaScriptEngine({ "text-generation": noWorker });
  const sampling = experiment({ moduleId: "text-generation", request: {
    prompt: "the cat", options: { mode: "sample", seed: 42, temperature: 0.8, topK: 3, topP: 0.9, repetitionPenalty: 1, maxNewTokens: 4 },
  } });
  assert.equal((await samplingEngine.supports(sampling, ready)).supported, true);
  assert.equal((await samplingEngine.supports({ ...sampling, preference: "hosted-ai" }, ready)).supported, false);
  assert.equal((await samplingEngine.supports({ ...sampling, request: { ...sampling.request, source: "remote" } }, ready)).supported, false);
  assert.equal((await samplingEngine.supports({ ...sampling, request: { ...sampling.request, prompt: "  " } }, ready)).supported, false);
  assert.equal((await samplingEngine.supports({ ...sampling, request: { ...sampling.request, options: { ...sampling.request.options, maxNewTokens: 7 } } }, ready)).supported, false);
  assert.equal((await samplingEngine.supports({ ...sampling, request: { ...sampling.request, options: { ...sampling.request.options, temperature: Number.NaN } } }, ready)).supported, false);
  const samplingEstimate = await samplingEngine.estimate(sampling);
  assert.equal(samplingEstimate.status, "not-measured");
  assert.equal(samplingEstimate.wallClockMs, null);
  assert.equal(samplingEstimate.peakMemoryBytes, null);

  const visionEngine = new JavaScriptEngine({ "computer-vision": noWorker });
  const vision = experiment({ moduleId: "computer-vision", request: { operation: "preview", kernel: "edge-x", stride: 1, threshold: 128 } });
  assert.equal((await visionEngine.supports(vision, ready)).supported, true);
  assert.equal((await visionEngine.supports({ ...vision, preference: "hosted-ai" }, ready)).supported, false);
  assert.equal((await visionEngine.supports({ ...vision, request: { ...vision.request, threshold: 256 } }, ready)).supported, false);
  assert.equal((await visionEngine.supports({ ...vision, request: { ...vision.request, kernel: "learned-cnn" } }, ready)).supported, false);
  const visionEstimate = await visionEngine.estimate(vision);
  assert.equal(visionEstimate.status, "not-measured");
  assert.equal(visionEstimate.wallClockMs, null);
  assert.equal(visionEstimate.peakMemoryBytes, null);
  assert.deepEqual(visionEstimate.resourceLimits, { imageEdgePixels: { max: 64 }, imagePixels: { max: 4096 }, threshold: { min: 0, max: 255 } });

  const retrievalEngine = new JavaScriptEngine({ retrieval: noWorker });
  const retrieval = experiment({ moduleId: "retrieval", request: {
    operation: "retrieve", queryId: "split-evidence", customQuery: "", chunkSize: 420, overlap: 64,
    topK: 5, topic: "all", k1: 1.2, b: 0.75, graphDepth: 2,
  } });
  assert.equal((await retrievalEngine.supports(retrieval, ready)).supported, true);
  assert.equal((await retrievalEngine.supports({ ...retrieval, preference: "hosted-ai" }, ready)).supported, false);
  assert.equal((await retrievalEngine.supports({ ...retrieval, request: { ...retrieval.request, topK: 6 } }, ready)).supported, false);
  assert.equal((await retrievalEngine.supports({ ...retrieval, request: { ...retrieval.request, topic: "private-corpus" } }, ready)).supported, false);
  assert.equal((await retrievalEngine.supports({ ...retrieval, request: { ...retrieval.request, executable: "run()" } }, ready)).supported, false);
  const retrievalEstimate = await retrievalEngine.estimate(retrieval);
  assert.equal(retrievalEstimate.status, "not-measured");
  assert.equal(retrievalEstimate.wallClockMs, null);
  assert.equal(retrievalEstimate.peakMemoryBytes, null);
  assert.deepEqual(retrievalEstimate.resourceLimits, { chunkChars: { min: 240, max: 760 }, overlapChars: { min: 0, max: 180 }, topK: { min: 1, max: 5 }, contextByteTokens: { min: 128, max: 4096 }, graphDepth: { min: 1, max: 3 }, queryChars: { max: 240 }, curatedSources: { max: 5 } });
});

test("inference efficiency is routed only with its exact bounded analytic config", async () => {
  const engine = new JavaScriptEngine({ "inference-efficiency": () => { throw new Error("support does not construct a worker"); } });
  const config = {
    hiddenSize: 32, layers: 2, queryHeads: 4, kvHeads: 2, batchSize: 1,
    promptTokens: 3, generatedTokens: 2, vocabularySize: 16, ffnMultiplier: 4, tileSize: 8,
  };
  const inference = experiment({ moduleId: "inference-efficiency", request: { config } });
  assert.equal((await engine.supports(inference, ready)).supported, true);
  assert.equal((await engine.supports({ ...inference, preference: "hosted-ai" }, ready)).supported, false);
  assert.equal((await engine.supports({ ...inference, request: { config: { ...config, hiddenSize: 42 } } }, ready)).supported, false);
  assert.equal((await engine.supports({ ...inference, request: { config: { ...config, extra: true } } }, ready)).supported, false);
  assert.equal((await engine.supports({ ...inference, request: { config, source: "remote" } }, ready)).supported, false);
  assert.equal((await engine.supports(inference, { ...ready, worker: false })).status, "unavailable");
  const estimate = await engine.estimate(inference);
  assert.equal(estimate.status, "not-measured");
  assert.equal(estimate.wallClockMs, null);
  assert.equal(estimate.peakMemoryBytes, null);
  assert.match(estimate.explanation, /closed-form architecture estimates/u);
});

test("JavaScript engine cancellation terminates the diffusion worker", async () => {
  let worker;
  class StubWorker {
    onmessage = null;
    onerror = null;
    onmessageerror = null;
    terminated = false;
    postMessage(message) {
      this.request = message;
      queueMicrotask(() => {
        this.onmessage?.({ data: this.event(1, "queued", { message: "accepted" }) });
        this.onmessage?.({ data: this.event(2, "started") });
      });
    }
    event(sequence, type, fields = {}) {
      return {
        schema_version: 1,
        protocol_version: 3,
        run_id: this.request.run_id,
        attempt_id: this.request.attempt_id,
        request_id: this.request.request_id,
        sequence,
        timestamp: new Date(Date.UTC(2026, 0, 1, 0, 0, sequence)).toISOString(),
        source: "JavaScript Web Worker",
        type,
        ...fields,
      };
    }
    terminate() { this.terminated = true; }
  }
  worker = new StubWorker();
  const engine = new JavaScriptEngine({ "generative-diffusion": () => worker });
  const controller = new AbortController();
  const diffusion = experiment({
    moduleId: "generative-diffusion",
    runId: "run-diffusion-cancel",
    request: { options: { steps: 8, betaStart: 0.02, betaEnd: 0.08, sampleCount: 64, seed: 7 } },
  });
  const iterator = engine.execute(diffusion, controller.signal)[Symbol.asyncIterator]();
  assert.equal((await iterator.next()).value.type, "queued");
  assert.equal((await iterator.next()).value.type, "started");
  const active = iterator.next();
  controller.abort();
  await assert.rejects(active, { name: "AbortError" });
  assert.equal(worker.terminated, true);
});

test("Pyodide execute streams correlated worker events and cancel targets the active run", async () => {
  const client = new LocalMlWorkerClient();
  const queued = [];
  let requestId = 0;
  client.runExperiment = (_request, onEvent, identity) => {
    requestId = 7;
    for (const [sequence, type] of [[1, "queued"], [2, "started"], [3, "result"]]) {
      const event = {
        schema_version: 1,
        protocol_version: 3,
        run_id: identity.runId,
        attempt_id: identity.attemptId,
        request_id: requestId,
        sequence,
        timestamp: new Date(Date.UTC(2026, 0, 1, 0, 0, sequence)).toISOString(),
        source: "Pyodide Web Worker",
        type,
        ...(type === "queued" ? { message: "queued" } : {}),
        ...(type === "result" ? { result: { score: 0.9 }, provenance: { engine: "Pyodide Web Worker" } } : {}),
      };
      queued.push(event);
      onEvent(event);
    }
    return { requestId, promise: Promise.resolve({ result: { score: 0.9 }, provenance: {} }) };
  };
  client.cancel = (id) => { requestId = id; };
  const engine = new PyodideEngine(client);
  const events = [];
  for await (const event of engine.execute(experiment(), new AbortController().signal)) events.push(event);
  assert.deepEqual(events, queued);

  const pendingClient = new LocalMlWorkerClient();
  let canceled = null;
  let rejectPending;
  pendingClient.runExperiment = () => ({ requestId: 11, promise: new Promise((_, reject) => { rejectPending = reject; }) });
  pendingClient.cancel = (id) => { canceled = id; rejectPending(new DOMException("Local computation canceled", "AbortError")); };
  const pendingEngine = new PyodideEngine(pendingClient);
  const iterator = pendingEngine.execute(experiment({ runId: "run-cancel" }), new AbortController().signal)[Symbol.asyncIterator]();
  const first = iterator.next();
  await pendingEngine.cancel("run-cancel");
  await assert.rejects(first, { name: "AbortError" });
  assert.equal(canceled, 11);
});