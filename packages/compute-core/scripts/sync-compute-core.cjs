"use strict";

/**
 * Sync compute-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * dedicated-worker-events imports the worker contract: package
 * source uses the schemas-package relative path, rewritten to the
 * frontend-relative specifier on copy (parity tests normalize it).
 * Coordinators, experiment engine, and the local-ml client stay
 * frontend-side until their registry/transport couplings extract.
 * The capability catalogs (classifier/dataset parameters, budgets,
 * pipeline evaluation) moved in with this extension: they are pure
 * data/logic with no imports.
 * The lab-artifact cluster (lab-artifact-contract, specialized-lab
 * -comparison, model-autopsy-artifact/-evaluation) imports packaged
 * lab cores in package source; the SPECIFIER_REWRITES map below
 * translates package-relative specifiers back to frontend-relative
 * ones on copy (parity tests normalize both directions). The same
 * treatment covers local-ml (type-only api/client alias + schemas
 * worker-contract), lab-route-capability (type-only lab registry),
 * pipeline-notebook-export (type-only schemas envelope), the
 * experiment engine, and the run coordinators (whose extensionless
 * frontend imports gain explicit .ts extensions in package source,
 * reversed file-scoped on copy).
 */

const fs = require("node:fs");
const path = require("node:path");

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

// Package-relative specifier -> frontend-relative specifier, applied
// only to the lab-artifact cluster files on copy.
const SPECIFIER_REWRITES = [
  ["../../schemas/src/run-artifact-envelope.ts", "./run-artifact-envelope.ts"],
  ["../../evaluation-core/src/evaluation-suite.ts", "./evaluation-suite.ts"],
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
  ["../../schemas/src/worker-contract.ts", "./worker-contract.ts"],
  ["../../module-registry/index.cjs", "./lab-registry.cjs"],
  ["../../schemas/src/run-artifact-envelope", "./run-artifact-envelope"],
  ["../../schemas/src/worker-contract", "./worker-contract"],
  ["../../rl-core/src/gridworld.ts", "../rl/gridworld.ts"],
];
const REWRITTEN_FILES = new Set([
  "lab-artifact-contract.ts",
  "specialized-lab-comparison.ts",
  "model-autopsy-artifact.ts",
  "model-autopsy-evaluation.ts",
  "lab-route-capability.ts",
  "pipeline-notebook-export.ts",
  "local-ml.ts",
  "experiment-engine.ts",
  "javascript-run-coordinator.ts",
  "pyodide-run-coordinator.ts",
  "sandbox-run-coordinator.ts",
]);

// The two type-only api/client imports use different frontend forms
// (relative in model-autopsy-artifact, "@/" alias in local-ml), so
// their reverse rewrites are file-scoped.
const FILE_SCOPED_REWRITES = {
  "model-autopsy-artifact.ts": [["../../../frontend/src/lib/api/client", "../api/client"]],
  "local-ml.ts": [["../../../frontend/src/lib/api/client", "@/lib/api/client"]],
  // Coordinators use extensionless frontend imports; package sources
  // carry explicit .ts extensions for Node resolution (reverse here
  // only — experiment-engine itself keeps its .ts-suffixed imports).
  "javascript-run-coordinator.ts": [["./experiment-engine.ts", "./experiment-engine"]],
  "pyodide-run-coordinator.ts": [
    ["./experiment-engine.ts", "./experiment-engine"],
    ["./local-runtime-probe.ts", "./local-runtime-probe"],
    ["./local-ml.ts", "./local-ml"],
  ],
  "sandbox-run-coordinator.ts": [["./experiment-engine.ts", "./experiment-engine"]],
};

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/compute");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`compute-core source missing: ${file}`);
  let contents = fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n");
  if (file === "dedicated-worker-events.ts") {
    contents = contents.replace("../../schemas/src/worker-contract.ts", "./worker-contract.ts");
  }
  if (REWRITTEN_FILES.has(file)) {
    for (const [from, to] of SPECIFIER_REWRITES) contents = contents.replaceAll(from, to);
    for (const [from, to] of FILE_SCOPED_REWRITES[file] ?? []) contents = contents.replaceAll(from, to);
  }
  fs.writeFileSync(target, contents);
}
console.log(`compute-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
