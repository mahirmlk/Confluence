import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "fairness-metrics.ts",
  "robustness-metrics.ts",
  "local-result-cache.ts",
  "local-runtime-probe.ts",
  "runtime-asset-cache.ts",
  "dedicated-worker-events.ts",
  "local-classifier-capabilities.ts",
  "local-dataset-capabilities.ts",
  "pipeline-evaluation.ts",
  "lab-artifact-contract.ts",
  "specialized-lab-comparison.ts",
  "model-autopsy-artifact.ts",
  "model-autopsy-evaluation.ts",
  "local-first-routing.ts",
  "lab-route-capability.ts",
  "pipeline-notebook-export.ts",
  "local-ml.ts",
  "experiment-engine.ts",
  "javascript-run-coordinator.ts",
  "pyodide-run-coordinator.ts",
  "sandbox-run-coordinator.ts",
];
// [package-relative specifier, frontend-relative specifier] pairs the
// sync script translates on copy; parity hashes normalize both forms.
const SPECIFIER_PAIRS = [
  ["../../schemas/src/worker-contract.ts", "./worker-contract.ts"],
  ["../../schemas/src/run-artifact-envelope.ts", "./run-artifact-envelope.ts"],
  ["../../evaluation-core/src/evaluation-suite.ts", "./evaluation-suite.ts"],
  ["../../../frontend/src/lib/api/client", "../api/client"],
  ["../../forecast-core/src/baselines.mjs", "../forecast/baselines.mjs"],
  ["../../math-core/src/vector-core.mjs", "../math/vector-core.mjs"],
  ["../../math-core/src/matrix-core.mjs", "../math/matrix-core.mjs"],
  ["../../math-core/src/matrix-svd-core.mjs", "../math/matrix-svd-core.mjs"],
  ["../../math-core/src/info-theory-core.mjs", "../math/info-theory-core.mjs"],
  ["../../math-core/src/bayes-core.mjs", "../math/bayes-core.mjs"],
  ["../../math-core/src/chain-rule-core.mjs", "../math/chain-rule-core.mjs"],
  ["../../math-core/src/binomial-core.mjs", "../math/binomial-core.mjs"],
  ["../../math-core/src/derivatives-core.mjs", "../math/derivatives-core.mjs"],
  ["../../math-core/src/span-core.mjs", "../math/span-core.mjs"],
  ["../../math-core/src/sampling-core.mjs", "../math/sampling-core.mjs"],
  ["../../math-core/src/optimization-core.mjs", "../math/optimization-core.mjs"],
  ["../../math-core/src/multivariable-core.mjs", "../math/multivariable-core.mjs"],
  ["../../math-core/src/mutual-information-core.mjs", "../math/mutual-information-core.mjs"],
  ["../../llm-core/src/sampling.mjs", "../transformer/sampling.mjs"],
  ["../../llm-core/src/tokenizer-core.mjs", "../llm/tokenizer-core.mjs"],
  ["../../llm-core/src/tokenizer-experiment.mjs", "../llm/tokenizer-experiment.mjs"],
  ["../../llm-core/src/inference-efficiency.mjs", "../llm/inference-efficiency.mjs"],
  ["../../retrieval-core/src/experiment.mjs", "../retrieval/experiment.mjs"],
  ["../../vision-core/src/image-ops.ts", "../vision/image-ops.ts"],
  ["../../transformer-core/src/experiment.ts", "../transformer/experiment.ts"],
  ["../../module-registry/index.cjs", "./lab-registry.cjs"],
  ["../../schemas/src/run-artifact-envelope", "./run-artifact-envelope"],
  ["../../schemas/src/worker-contract", "./worker-contract"],
  ["../../rl-core/src/gridworld.ts", "../rl/gridworld.ts"],
  ["./experiment-engine.ts", "./experiment-engine"],
  ["./local-runtime-probe.ts", "./local-runtime-probe"],
  ["./local-ml.ts", "./local-ml"],
];
// local-ml's frontend form uses the "@/lib/api/client" alias while
// model-autopsy-artifact uses "../api/client"; canonicalize the alias
// to the package form before tokenizing pairs.
const normalize = (text) => SPECIFIER_PAIRS.reduce(
  (acc, [pkg, front], index) => acc.replaceAll(pkg, `SPEC${index}`).replaceAll(front, `SPEC${index}`),
  text.replace(/\r\n/gu, "\n").replaceAll("@/lib/api/client", "../../../frontend/src/lib/api/client"),
);
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("every synced file matches its frontend copy (EOL + contract-specifier normalized)", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/compute", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/compute-core");
  assert.equal(pkg.private, true);
  for (const sub of ["dedicated-worker-events", "runtime-asset-cache", "local-runtime-probe", "local-result-cache", "fairness-metrics", "robustness-metrics", "local-classifier-capabilities", "local-dataset-capabilities", "pipeline-evaluation", "lab-artifact-contract", "specialized-lab-comparison", "model-autopsy-artifact", "model-autopsy-evaluation", "local-first-routing", "lab-route-capability", "pipeline-notebook-export", "local-ml", "experiment-engine", "javascript-run-coordinator", "pyodide-run-coordinator", "sandbox-run-coordinator"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-compute-core/u);
});

test("package sources run standalone (wilson interval + cache revision)", async () => {
  const fairness = await import("../src/fairness-metrics.ts");
  const interval = fairness.wilson95(40, 100);
  assert.ok(interval.lower > 0.3 && interval.upper < 0.55, `wilson95 ${JSON.stringify(interval)}`);
  assert.equal(fairness.wilson95(0, 0), null);
  const cache = await import("../src/local-result-cache.ts");
  assert.match(cache.LOCAL_RESULT_CACHE_REVISION, /^worker-ml-core-/u);
  const events = await import("../src/dedicated-worker-events.ts");
  assert.equal(typeof events.bindDedicatedWorkerEvents, "function");
});

test("capability catalogs run standalone (parameters, budgets, pipeline evaluation)", async () => {
  const classifiers = await import("../src/local-classifier-capabilities.ts");
  assert.equal(classifiers.LOCAL_CLASSIFIER_ALGORITHMS.length, 15);
  assert.equal(classifiers.isLocalClassifierAlgorithm("knn"), true);
  assert.equal(classifiers.isLocalClassifierAlgorithm("spectral"), false);
  assert.deepEqual(classifiers.localClassifierParameterKeys("knn"), ["n_neighbors"]);
  assert.deepEqual(classifiers.localClassifierParameterKeys("logistic-regression"), ["C"]);
  assert.equal(classifiers.localClassifierParameterKeys("nope"), null);
  assert.deepEqual(classifiers.localClassifierBudget("knn", "blobs"), { rows: 1000, grid: 120, classes: 10 });
  assert.equal(classifiers.localClassifierParameterError("knn", { n_neighbors: 5 }), null);
  assert.match(classifiers.localClassifierParameterError("knn", { n_neighbors: 0 }), /at least 1 and at most 30/u);

  const datasets = await import("../src/local-dataset-capabilities.ts");
  assert.equal(datasets.isLocalBuiltinClassificationDataset("iris"), true);
  assert.equal(datasets.isLocalBuiltinClassificationDataset("blobs"), false, "blobs is synthetic, not builtin");
  assert.equal(datasets.localBuiltinClassificationRowLimit("iris"), 150);
  assert.equal(datasets.isLocalSyntheticClassificationDataset("blobs-3class"), true);
  assert.equal(datasets.localSyntheticClassificationClassCount("blobs-3class"), 3);
  assert.equal(datasets.supportsLocalLdaDataset("iris"), true);
  assert.equal(datasets.supportsLocalLdaDataset("blobs"), false);

  const pipeline = await import("../src/pipeline-evaluation.ts");
  assert.equal(pipeline.PIPELINE_EVALUATOR_VERSION, "binary-classification-v1");
  const evaluation = {
    evaluator_version: pipeline.PIPELINE_EVALUATOR_VERSION,
    source_sha256: "a".repeat(64),
    feature_names: ["f1"],
    target_name: "y",
    class_names: ["neg", "pos"],
    source_row_count: 16,
    included_row_count: 16,
    excluded_row_count: 0,
    split: { strategy: "holdout", test_fraction: 0.25, random_state: 42, holdout_row_ids: ["r1", "r2", "r3", "r4"] },
    positive_class_id: 1,
    score_order: [0, 1],
    cases: [
      { row_id: "r1", status: "evaluated", expected_class: 0, predicted_class: 0, class_scores: [0.9, 0.1] },
      { row_id: "r2", status: "evaluated", expected_class: 1, predicted_class: 1, class_scores: [0.2, 0.8] },
      { row_id: "r3", status: "evaluated", expected_class: 1, predicted_class: 0, class_scores: [0.7, 0.3] },
      { row_id: "r4", status: "evaluated", expected_class: 0, predicted_class: 1, class_scores: [0.4, 0.6] },
    ],
  };
  const summary = pipeline.derivePipelineEvaluation(evaluation);
  assert.equal(summary.status, "complete");
  assert.equal(summary.accuracy.value, 0.5);
  assert.deepEqual(summary.confusion_matrix, [[1, 1], [1, 1]]);
  assert.equal(summary.coverage, 1);
  const key = pipeline.pipelineEvaluationCompatibilityKey(evaluation);
  assert.equal(key, pipeline.pipelineEvaluationCompatibilityKey(evaluation), "compatibility key is stable");
  assert.notEqual(key, pipeline.pipelineEvaluationCompatibilityKey({ ...evaluation, source_row_count: 17 }), "compatibility key reacts to source changes");
});

test("lab-artifact cluster runs standalone (full cross-package import graph)", async () => {
  const lab = await import("../src/lab-artifact-contract.ts");
  assert.equal(lab.GUEST_LAB_ARTIFACT_MODULES.length, 28);
  for (const moduleId of ["forecasting", "model-autopsy", "transformer-microscope", "generative-diffusion"]) {
    assert.ok(lab.GUEST_LAB_ARTIFACT_MODULES.includes(moduleId), `missing guest module ${moduleId}`);
  }
  await assert.rejects(lab.validateGuestLabRunArtifact(null), /malformed or unsupported/u);
  assert.equal(typeof lab.compareGuestLabRunArtifacts, "function");

  const specialized = await import("../src/specialized-lab-comparison.ts");
  assert.equal(specialized.compareSpecializedLabArtifacts([], []), null);

  const autopsy = await import("../src/model-autopsy-artifact.ts");
  assert.equal(autopsy.MODEL_AUTOPSY_ARTIFACT_VERSION, "model-autopsy-v1");
  assert.equal(autopsy.validateModelAutopsyArtifactEnvelope({}), false);
  assert.equal(autopsy.validateModelAutopsyArtifactPayload(null), false);
  assert.equal(autopsy.validateModelAutopsyArtifactPayload({}), false);

  const evaluation = await import("../src/model-autopsy-evaluation.ts");
  assert.deepEqual(evaluation.adaptModelAutopsyEvaluation(null), {
    available: false,
    reason: "Model Autopsy payload is not valid saved evidence.",
  });
});

test("routing, readiness, notebook export, and local-ml client run standalone", async () => {
  const readiness = await import("../src/lab-route-capability.ts");
  const caps = (over) => ({ javascript: true, worker: true, webAssembly: true, pyodideProbePassed: true, ...over });
  assert.deepEqual(readiness.resolveLabRouteReadiness("javascript", caps({})), {
    status: "ready", engine: "javascript",
    reason: "This lab's JavaScript route is available in the active browser.",
  });
  assert.equal(readiness.resolveLabRouteReadiness("javascript", caps({ javascript: false })).status, "unavailable");
  assert.equal(readiness.resolveLabRouteReadiness("pyodide", caps({ worker: false })).reason, "This browser cannot start the local compute worker required by this route.");
  assert.equal(readiness.resolveLabRouteReadiness("pyodide", caps({ pyodideProbePassed: false })).status, "unverified");
  assert.equal(readiness.resolveLabRouteReadiness("pyodide", caps({ pyodideProbeFailed: true })).status, "unavailable");
  assert.equal(readiness.resolveLabRouteReadiness("sandbox", caps({})).status, "ready");

  const routing = await import("../src/local-first-routing.ts");
  const knnSelection = {
    family: "classification", algorithm: "knn", datasetName: "blobs", dataSource: "synthetic",
    hasUploadedDataset: false, hasCustomDataset: false, nSamples: 100, resolution: 60, noise: 0.2, hyperparameters: {},
  };
  assert.equal(routing.supportsLocalFirstRun(knnSelection), true);
  assert.equal(routing.localFirstRunLimitReason(knnSelection), null);
  const spectral = { ...knnSelection, algorithm: "spectral" };
  assert.equal(routing.supportsLocalFirstRun(spectral), false);
  assert.equal(routing.localFirstRunLimitReason(spectral), "This experiment does not have a local worker route yet.");
  assert.equal(routing.supportsLocalUploadedClassification("knn"), true);
  assert.equal(routing.supportsLocalUploadedClassification("spectral"), false);

  const localMl = await import("../src/local-ml.ts");
  assert.equal(localMl.LOCAL_WORKER_PROTOCOL_VERSION, 3);
  assert.equal(typeof localMl.LocalMlWorkerClient, "function");

  const notebook = await import("../src/pipeline-notebook-export.ts");
  assert.equal(typeof notebook.downloadPipelineArtifactNotebook, "function");
  const schemas = await import("../../schemas/src/run-artifact-envelope.ts");
  const generic = await schemas.createRunArtifactEnvelope({
    run_id: "probe-run-1", module_id: "pipeline-engineering", execution_mode: "live-local",
    created_at: "2026-01-01T00:00:00.000Z", engine_id: "PyodideEngine",
    provenance: { engine: "Pyodide Web Worker", pyodide_version: "0.28.0", python_version: "3.12.0", scikit_learn_version: "1.6.0", scikit_image_version: null, numpy_version: "2.0.0", seed: 42, ml_core_sha256: "b".repeat(64) },
    config_field: "config", payload: { config: { algorithm: "knn" }, result: { ok: true } },
  });
  assert.throws(() => notebook.createPipelineArtifactNotebook(generic), /mapped CSV Pipeline Engineering artifact is required/u);
});

test("experiment engine registry runs standalone (catalog routing, no remote engines)", async () => {
  const engine = await import("../src/experiment-engine.ts");
  assert.match(engine.createLocalExperimentIdentity("run"), /^run-[0-9a-f-]{36}$/u);
  assert.match(engine.createLocalExperimentIdentity("attempt"), /^attempt-[0-9a-f-]{36}$/u);

  const caps = { javascript: true, worker: true, webAssembly: true, pyodideProbePassed: true };
  const registry = new engine.ComputeEngineRegistry();
  assert.throws(
    () => registry.register({ id: "RemoteCPUEngine" }),
    /must remain outside the local scientific compute registry/u,
  );

  const unknown = await registry.route({ moduleId: "no-such-lab", request: {} }, caps);
  assert.equal(unknown.engine, null);
  assert.equal(unknown.support.status, "unsupported");
  assert.equal(unknown.support.reason, "The experiment has no shared engine capability record.");

  const unregistered = await registry.route({ moduleId: "classical-ml-workspace", request: {} }, caps);
  assert.equal(unregistered.engine, null);
  assert.equal(unregistered.support.reason, "The catalog requires PyodideEngine, but that adapter is not registered in this browser.");
  assert.equal(unregistered.support.engineId, "PyodideEngine");

  const fake = {
    id: "PyodideEngine",
    supports: async () => ({ supported: true, status: "ready", reason: "fake", engineId: "PyodideEngine", commandValidation: "valid" }),
    estimate: async () => null,
    run: async () => {},
  };
  registry.register(fake);
  assert.throws(() => registry.register(fake), /already registered/u);
  const routed = await registry.route({ moduleId: "classical-ml-workspace", request: {} }, caps);
  assert.equal(routed.engine, fake);
  assert.equal(routed.support.status, "ready");

  assert.equal(new engine.PyodideEngine({}).id, "PyodideEngine");
  assert.equal(new engine.JavaScriptEngine({}).id, "JavaScriptEngine");
  assert.equal(typeof engine.SandboxAgentEngine, "function");
  assert.equal(typeof engine.TensorFlowEngine, "function");

  const coordinators = await Promise.all([
    import("../src/javascript-run-coordinator.ts"),
    import("../src/pyodide-run-coordinator.ts"),
    import("../src/sandbox-run-coordinator.ts"),
  ]);
  assert.equal(typeof coordinators[0].JavaScriptRunCoordinator, "function");
  assert.equal(typeof coordinators[1].PyodideRunCoordinator, "function");
  assert.equal(typeof coordinators[2].SandboxRunCoordinator, "function");
});
