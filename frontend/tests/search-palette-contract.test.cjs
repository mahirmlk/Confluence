"use strict";

const test = require("node:test");
const assert = require("node:assert/strict");
const path = require("node:path");
const fs = require("node:fs");
const {
  MAX_RESULTS,
  PALETTE_PAGES,
  filterPaletteItems,
} = require("../src/components/layout/search-palette-contract.cjs");
const { LAB_MODULES, COMPUTE_LABELS } = require("@confluence/module-registry");
const labsPage = fs.readFileSync(path.join(__dirname, "../src/app/labs/page.tsx"), "utf8");
const benchCatalogue = fs.readFileSync(path.join(__dirname, "../src/components/bench/Bench.tsx"), "utf8");
const appPage = (fs.readFileSync(path.join(__dirname, "../src/components/lab/ExperimentView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabShell.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/CompareView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/NotebookView.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/SetupFolder.tsx"), "utf8") + fs.readFileSync(path.join(__dirname, "../src/components/lab/LabSession.tsx"), "utf8"));
const classicalRoute = fs.readFileSync(path.join(__dirname, "../src/app/labs/ml/classical/page.tsx"), "utf8");
const coordinator = fs.readFileSync(path.join(__dirname, "../../packages/compute-core/src/pyodide-run-coordinator.ts"), "utf8");

test("palette pages point only to routes that exist in the current app", () => {
  const routeFiles = {
    "/": "../src/app/page.tsx",
    "/labs": "../src/app/labs/page.tsx",
    "/app": "../src/app/app/page.tsx",
    "/app?view=experiment": "../src/app/app/page.tsx",
    "/app?view=compare": "../src/app/app/page.tsx",
    "/app?view=notebook": "../src/app/app/page.tsx",
    "/algorithms": "../src/app/algorithms/page.tsx",
    "/labs/reinforcement": "../src/app/labs/reinforcement/page.tsx",
    "/paper-trail": "../src/app/paper-trail/page.tsx",
    "/datasets": "../src/app/datasets/page.tsx",
    "/labs/copilot": "../src/app/labs/copilot/page.tsx",
    "/labs/retrieval/ingestion": "../src/app/labs/retrieval/ingestion/page.tsx",
    "/workspace": "../src/app/workspace/page.tsx",
    "/evals": "../src/app/evals/page.tsx",
    "/docs": "../src/app/docs/page.tsx",
    "/research/attention": "../src/app/research/attention/page.tsx",
    "/research/resnet": "../src/app/research/resnet/page.tsx",
    "/research/lora": "../src/app/research/lora/page.tsx",
    "/research/flash-attention": "../src/app/research/flash-attention/page.tsx",
    "/research/ddpm": "../src/app/research/ddpm/page.tsx",
    "/research/dpo": "../src/app/research/dpo/page.tsx",
    "/research/moe": "../src/app/research/moe/page.tsx",
    "/research/flow-matching": "../src/app/research/flow-matching/page.tsx",
    "/research/batch-norm": "../src/app/research/batch-norm/page.tsx",
    "/research/adam": "../src/app/research/adam/page.tsx",
    "/research/gan": "../src/app/research/gan/page.tsx",
    "/research/vae": "../src/app/research/vae/page.tsx",
    "/research/bert": "../src/app/research/bert/page.tsx",
    "/research/vit": "../src/app/research/vit/page.tsx",
    "/research/clip": "../src/app/research/clip/page.tsx",
    "/research/ppo": "../src/app/research/ppo/page.tsx",
    "/labs/neural": "../src/app/labs/neural/page.tsx",
    "/labs/ml/logistic-regression": "../src/app/labs/ml/logistic-regression/page.tsx",
    "/labs/ml/classical": "../src/app/labs/ml/classical/page.tsx",
    "/labs/pipelines": "../src/app/labs/pipelines/page.tsx",
    "/labs/agents": "../src/app/labs/agents/page.tsx",
    "/labs/agents/guardrails": "../src/app/labs/agents/guardrails/page.tsx",
    "/labs/agent-evaluation": "../src/app/labs/agent-evaluation/page.tsx",
    "/labs/vision": "../src/app/labs/vision/page.tsx",
    "/labs/generative": "../src/app/labs/generative/page.tsx",
    "/labs/generative#flow-matching": "../src/app/labs/generative/page.tsx",
    "/labs/retrieval": "../src/app/labs/retrieval/page.tsx",
    "/learn": "../src/app/learn/page.tsx",
    "/labs/foundations/vectors": "../src/app/labs/foundations/vectors/page.tsx",
    "/labs/foundations/matrices": "../src/app/labs/foundations/matrices/page.tsx",
    "/labs/foundations/svd": "../src/app/labs/foundations/svd/page.tsx",
    "/labs/foundations/information-theory": "../src/app/labs/foundations/information-theory/page.tsx",
    "/labs/foundations/bayes": "../src/app/labs/foundations/bayes/page.tsx",
    "/labs/foundations/chain-rule": "../src/app/labs/foundations/chain-rule/page.tsx",
    "/labs/foundations/discrete-probability": "../src/app/labs/foundations/discrete-probability/page.tsx",
    "/labs/foundations/derivatives": "../src/app/labs/foundations/derivatives/page.tsx",
    "/labs/foundations/span-bases": "../src/app/labs/foundations/span-bases/page.tsx",
    "/labs/foundations/sampling-statistics": "../src/app/labs/foundations/sampling-statistics/page.tsx",
    "/labs/foundations/optimization": "../src/app/labs/foundations/optimization/page.tsx",
    "/labs/foundations/multivariable-calculus": "../src/app/labs/foundations/multivariable-calculus/page.tsx",
    "/labs/foundations/mutual-information": "../src/app/labs/foundations/mutual-information/page.tsx",
    "/labs/transformer": "../src/app/labs/transformer/page.tsx",
    "/labs/tokenizer": "../src/app/labs/tokenizer/page.tsx",
    "/labs/text-generation": "../src/app/labs/text-generation/page.tsx",
    "/labs/inference-efficiency": "../src/app/labs/inference-efficiency/page.tsx",
    "/labs/forecasting": "../src/app/labs/forecasting/page.tsx",
  };

  const staticPages = [
    ["Home", "/"], ["Interactive labs", "/labs"], ["Launch ML visualizer", "/app"],
    ["ML Lab — Experiment", "/app?view=experiment"], ["ML Lab — Compare", "/app?view=compare"], ["ML Lab — Notebook", "/app?view=notebook"],
    ["Model suggestions", "/app"], ["Training playback", "/app"], ["Live training", "/app"], ["Reading view", "/app"], ["Lab Bench studies", "/labs"],
    ["Algorithm encyclopedia", "/algorithms"], ["Paper trail", "/paper-trail"],
    ["Dataset Studio", "/datasets"], ["Grounded Copilot", "/labs/copilot"], ["Your documents (RAG ingestion)", "/labs/retrieval/ingestion"], ["Workspace", "/workspace"], ["Evaluation Studio", "/evals"], ["Documentation", "/docs"], ["Learn foundations", "/learn"], ["Attention paper", "/research/attention"], ["ResNet paper", "/research/resnet"], ["LoRA paper", "/research/lora"], ["FlashAttention paper", "/research/flash-attention"], ["DDPM paper", "/research/ddpm"], ["DPO paper", "/research/dpo"], ["Mixture of Experts paper", "/research/moe"], ["Flow Matching paper", "/research/flow-matching"], ["Batch Normalization paper", "/research/batch-norm"], ["Adam paper", "/research/adam"], ["GAN paper", "/research/gan"], ["VAE paper", "/research/vae"], ["BERT paper", "/research/bert"], ["ViT paper", "/research/vit"], ["CLIP paper", "/research/clip"], ["PPO paper", "/research/ppo"],
  ];
  assert.deepEqual(PALETTE_PAGES.map(({ label, href }) => [label, href]), [
    ...staticPages,
    ...LAB_MODULES.map(({ title, href }) => [title, href]),
  ]);
  for (const { href } of PALETTE_PAGES) {
    const routeFile = routeFiles[href];
    assert.ok(routeFile, `no route fixture registered for ${href}`);
    assert.ok(fs.existsSync(path.resolve(__dirname, routeFile)), `route does not exist: ${href}`);
  }
});

test("vision lab is discoverable by its scientific domain in the palette", () => {
  assert.deepEqual(filterPaletteItems(PALETTE_PAGES, "vision"), [
    { label: "Computer Vision Lab", href: "/labs/vision", hint: "Lab" },
  ]);
});

test("analytic diffusion lab is discoverable in the palette", () => {
  assert.deepEqual(filterPaletteItems(PALETTE_PAGES, "diffusion"), [
    { label: "Diffusion Lab", href: "/labs/generative", hint: "Lab" },
  ]);
});

test("lab registry has unique routes and truthful local compute labels", () => {
  assert.equal(new Set(LAB_MODULES.map(({ id }) => id)).size, LAB_MODULES.length);
  assert.equal(new Set(LAB_MODULES.map(({ href }) => href)).size, LAB_MODULES.length);
  assert.ok(LAB_MODULES.length >= 16);
  for (const lab of LAB_MODULES) {
    assert.ok(lab.title && lab.description && lab.evidence, lab.id);
    assert.ok(COMPUTE_LABELS[lab.compute], `${lab.id} has a recognized compute mode`);
    assert.equal(PALETTE_PAGES.filter(({ href }) => href === lab.href).length, 1, `${lab.id} appears once in search`);
  }
});

test("the Classical ML catalog route preserves /app and routes local previews through the shared engine", () => {
  const classical = LAB_MODULES.find(({ id }) => id === "classical-ml-workspace");
  assert.equal(classical.href, "/labs/ml/classical");
  assert.match(classicalRoute, /export \{ default \} from "\.\.\/\.\.\/\.\.\/app\/page"/u);
  assert.match(appPage, /new PyodideRunCoordinator\(worker\)/u);
  assert.match(appPage, /runCataloguedLocal<RegressionResponse>/u);
  assert.match(appPage, /runCataloguedLocal<DimReductionResponse>/u);
  assert.match(appPage, /runCataloguedLocal<PredictionResponse>/u);
  for (const resultType of [
    "ClassificationMetrics", "RegressionMetricsResponse", "ClassificationCrossValidationResponse",
    "RegressionCrossValidationResponse", "CoefficientResponse", "LearningCurveResponse",
    "ModelAutopsyResponse", "PermutationImportanceResponse", "LocalCalibrationResult",
    "LocalFairnessResult", "LocalRobustnessResult",
  ]) assert.match(appPage, new RegExp(`runCataloguedLocal<${resultType}>`, "u"));
  assert.doesNotMatch(appPage, /\.run(?:Autopsy|PermutationImportance|Calibration|Fairness|Robustness|ClassificationMetrics|RegressionMetrics|ClassificationCrossValidation|ClassificationCoefficients|ClassificationLearningCurve|RegressionLearningCurve|RegressionCrossValidation)\(/u);
  assert.match(appPage, /cancelLocalRequest\(analysisRequestRef\.current\)/u);
  assert.match(appPage, /analysisRequestRef\.current = requestId/u);
  assert.match(coordinator, /registry\.route\(experiment/u);
  assert.match(coordinator, /preference: "local-only"/u);
  assert.match(coordinator, /route\.engine\.execute\(experiment, controller\.signal\)/u);
  assert.match(coordinator, /estimate\.explanation/u);
});

test("reviewed lab capability metadata records real modes, limits, and exports", () => {
  const logistic = LAB_MODULES.find(({ id }) => id === "logistic-regression");
  const classical = LAB_MODULES.find(({ id }) => id === "classical-ml-workspace");
  const neural = LAB_MODULES.find(({ id }) => id === "neural-network");
  const pipeline = LAB_MODULES.find(({ id }) => id === "pipeline-engineering");
  const forecast = LAB_MODULES.find(({ id }) => id === "forecasting");
  const vectors = LAB_MODULES.find(({ id }) => id === "vectors");
  const diffusion = LAB_MODULES.find(({ id }) => id === "generative-diffusion");
  const efficiency = LAB_MODULES.find(({ id }) => id === "inference-efficiency");
  assert.deepEqual(logistic.capabilities.presets, ["logistic-default", "logistic-strong-regularization"]);
  assert.deepEqual(logistic.learningLink, { href: "/learn", label: "Continue with the probability-threshold lesson" });
  assert.deepEqual(logistic.capabilities.resourceLimits, { samples: { min: 10, max: 1000 }, gridResolution: { min: 10, max: 120 } });
  assert.ok(logistic.capabilities.exportFormats.includes("Python"));
  assert.ok(neural.capabilities.supportedModes.includes("checkpoint inspection"));
  assert.ok(neural.capabilities.evaluators.some((value) => value.includes("held-out validation")));
  assert.equal(pipeline.capabilities.schemaVersion, 1);
  assert.deepEqual(pipeline.capabilities.resourceLimits.rows, { min: 120, max: 1000 });
  assert.ok(pipeline.capabilities.exportFormats.includes("Python reproduction script"));
  assert.deepEqual(forecast.capabilities.resourceLimits.seriesLength, { min: 48, max: 240 });
  assert.ok(forecast.capabilities.evaluators.includes("holdout RMSE"));
  assert.deepEqual(vectors.capabilities.resourceLimits, { dimensions: 2, componentMagnitude: { min: -5, max: 5 } });
  assert.deepEqual(diffusion.capabilities.resourceLimits.diffusionSteps, { min: 8, max: 100 });
  assert.ok(diffusion.capabilities.exportFormats.includes("JSON run artifact schema v1"));
  assert.deepEqual(efficiency.capabilities.evaluators, []);
  assert.ok(efficiency.capabilities.modelRevision.includes("not a benchmark"));
  for (const lab of [logistic, neural, pipeline, forecast, vectors, diffusion, efficiency]) {
    assert.ok(lab.capabilities.supportedModes.length, `${lab.id} has a shipped mode`);
    assert.ok(lab.capabilities.resourceLimits && typeof lab.capabilities.resourceLimits === "object", lab.id);
    assert.ok(Array.isArray(lab.capabilities.presets), lab.id);
    assert.ok(Array.isArray(lab.capabilities.visualArtifacts), lab.id);
    assert.ok(Array.isArray(lab.capabilities.evaluators), lab.id);
    assert.ok(Array.isArray(lab.capabilities.exportFormats), lab.id);
    assert.ok(lab.capabilities.dataRevision, lab.id);
    assert.ok(lab.capabilities.modelRevision, lab.id);
  }
  assert.equal(LAB_MODULES.filter(({ capabilities }) => capabilities).length, 30, "all catalog routes publish reviewed capability records");
  assert.equal(classical.href, "/labs/ml/classical");
  assert.equal(classical.compute, "pyodide");
  assert.ok(classical.capabilities.supportedModes.some((mode) => mode.includes("explicit server-backed /app mode")));
  assert.equal(classical.capabilities.resourceLimits.uploadedCsvBytes.max, 10_485_760);
  for (const lab of LAB_MODULES) {
    const { capabilities } = lab;
    assert.ok(capabilities, `${lab.id} has a reviewed capability record`);
    assert.ok(capabilities.supportedModes.length, `${lab.id} has at least one implemented mode`);
    assert.ok(capabilities.dataRevision && capabilities.modelRevision, `${lab.id} has data/model provenance`);
    assert.ok(Array.isArray(capabilities.exportFormats), `${lab.id} explicitly lists exports, including none`);
    assert.equal(capabilities.capabilitySchemaVersion, 2, `${lab.id} uses capability contract v2`);
    assert.ok(Number.isInteger(capabilities.configSchemaVersion) && capabilities.configSchemaVersion > 0, `${lab.id} versions its run config`);
    assert.ok(capabilities.presets.includes(capabilities.defaultPresetId), `${lab.id} names an implemented default preset`);
    assert.equal(capabilities.lessonRoute, lab.href, `${lab.id} resolves its learning context to its own route`);
    assert.ok(capabilities.engineId && capabilities.deviceRequirements.length, `${lab.id} declares its local engine/device requirements`);
    assert.deepEqual(capabilities.exports.map(({ format }) => format), capabilities.exportFormats, `${lab.id} export declarations match implemented formats`);
    assert.equal(capabilities.computeEstimate.basis, "resourceLimits", `${lab.id} estimates from declared limits`);
    assert.equal(capabilities.computeEstimate.status, "not-measured", `${lab.id} does not fabricate browser cost measurements`);
    assert.equal(capabilities.computeEstimate.wallClockMs, null, `${lab.id} does not invent wall time`);
    assert.equal(capabilities.computeEstimate.peakMemoryBytes, null, `${lab.id} does not invent peak memory`);
  }
});

test("the lab directory exposes user-relevant run details without presenting revision markers as schemas", () => {
  // The Lab Bench catalogue (LAB_BENCH.md) replaces the old module table:
  // run details now render per study in Bench.tsx, fed by the registry
  // mapping in labs/page.tsx. The same labels and truthfulness rules apply.
  assert.match(benchCatalogue, /<details className="mt-2 rounded-md border/);
  for (const label of ["Modes:", "Inputs:", "Limits:", "Presets:", "Outputs:", "Evaluation:", "Exports:", "Data:", "Model\/compute:", "Learning context:", "Browser requirements:"]) {
    assert.ok(benchCatalogue.includes(label), `directory shows ${label}`);
  }
  assert.match(benchCatalogue, /No evaluator implemented/);
  assert.match(benchCatalogue, /No export implemented/);
  assert.match(benchCatalogue, /Default preset:/);
  assert.match(benchCatalogue, /Run details/);
  assert.match(benchCatalogue, /Explanations are integrated into this lab\./);
  assert.doesNotMatch(benchCatalogue, /Config schema:/);
  assert.doesNotMatch(benchCatalogue, /Engine\/device:/);
  assert.match(benchCatalogue, /Compute estimate:/);
  assert.doesNotMatch(benchCatalogue, /<Link[^>]*>[^<]*<details/);
  assert.match(labsPage, /learningHref: module\.learningLink\?\.href/);
  assert.match(labsPage, /compute: COMPUTE_LABELS\[module\.compute\]/);
});

test("search filters real algorithm metadata and caps results", () => {
  const algorithms = [
    { label: "K Nearest Neighbors", name: "knn", taxonomyTag: "neighbors", family: "classification" },
    { label: "K Means", name: "kmeans", taxonomyTag: "centroids", family: "clustering" },
  ];

  assert.deepEqual(filterPaletteItems(algorithms, "cluster"), [algorithms[1]]);
  assert.deepEqual(filterPaletteItems(algorithms, "   "), algorithms);
  assert.deepEqual(filterPaletteItems(algorithms, "", 1), algorithms.slice(0, 1));
  assert.equal(MAX_RESULTS, 7);
});