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
  ["@confluence/schemas/run-artifact-envelope", "./run-artifact-envelope.ts"],
  // (evaluation edge retired in pnpm Phase 3 leaf batch 2)
  // (forecast edge retired in pnpm Phase 3 leaf batch 2)
  ["@confluence/math-core/vector-core", "../math/vector-core.mjs"],
  ["@confluence/math-core/matrix-core", "../math/matrix-core.mjs"],
  ["@confluence/math-core/matrix-svd-core", "../math/matrix-svd-core.mjs"],
  ["@confluence/math-core/info-theory-core", "../math/info-theory-core.mjs"],
  ["@confluence/math-core/bayes-core", "../math/bayes-core.mjs"],
  ["@confluence/math-core/chain-rule-core", "../math/chain-rule-core.mjs"],
  ["@confluence/math-core/binomial-core", "../math/binomial-core.mjs"],
  ["@confluence/math-core/derivatives-core", "../math/derivatives-core.mjs"],
  ["@confluence/math-core/span-core", "../math/span-core.mjs"],
  ["@confluence/math-core/sampling-core", "../math/sampling-core.mjs"],
  ["@confluence/math-core/optimization-core", "../math/optimization-core.mjs"],
  ["@confluence/math-core/multivariable-core", "../math/multivariable-core.mjs"],
  ["@confluence/math-core/mutual-information-core", "../math/mutual-information-core.mjs"],
  ["@confluence/llm-core/sampling", "../transformer/sampling.mjs"],
  ["@confluence/llm-core/tokenizer-core", "../llm/tokenizer-core.mjs"],
  ["@confluence/llm-core/tokenizer-experiment", "../llm/tokenizer-experiment.mjs"],
  ["@confluence/llm-core/inference-efficiency", "../llm/inference-efficiency.mjs"],
  ["@confluence/retrieval-core/experiment", "../retrieval/experiment.mjs"],
  ["@confluence/vision-core/image-ops", "../vision/image-ops.ts"],
  ["@confluence/transformer-core/experiment", "../transformer/experiment.ts"],
  ["@confluence/schemas/worker-contract", "./worker-contract.ts"],
  ["@confluence/module-registry", "./lab-registry.cjs"],
  // (extensionless schemas forms collapse onto the workspace
  // specifiers above; copies canonicalize to the .ts forms.)
  // (rl edge retired in pnpm Phase 3 leaf batch 2)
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
  // (api/client edge retired in pnpm Phase 3 batch 3: copies import the workspace package)
  // (api/client edge retired in pnpm Phase 3 batch 3: copies import the workspace package)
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
    contents = contents.replace("@confluence/schemas/worker-contract", "./worker-contract.ts");
  }
  if (REWRITTEN_FILES.has(file)) {
    for (const [from, to] of SPECIFIER_REWRITES) contents = contents.replaceAll(from, to);
    for (const [from, to] of FILE_SCOPED_REWRITES[file] ?? []) contents = contents.replaceAll(from, to);
  }
  fs.writeFileSync(target, contents);
}
console.log(`compute-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
