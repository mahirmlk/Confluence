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
];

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
  fs.writeFileSync(target, contents);
}
console.log(`compute-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
