"use strict";

/**
 * Sync storage-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Package sources import packaged cores directly (compute-core
 * catalogs + lab-artifact-contract, schemas envelope, datasets
 * handoff, visualization colors); SPECIFIER_REWRITES translates
 * them back to frontend-relative specifiers on copy (parity tests
 * normalize both directions). cloud-sync's type-only import of the
 * generated cloud API types is rewritten the same way.
 * Workspace UI (run library pages) stays frontend-side.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  "guest-runs.ts",
  "guest-run-svg.ts",
  "grounded-copilot.mjs",
  "grounded-copilot.d.mts",
  "cloud-sync.ts",
  "storage-errors.ts",
];

const SPECIFIER_REWRITES = [
  ["../../compute-core/src/local-classifier-capabilities.ts", "../compute/local-classifier-capabilities.ts"],
  ["../../compute-core/src/local-dataset-capabilities.ts", "../compute/local-dataset-capabilities.ts"],
  ["../../compute-core/src/lab-artifact-contract.ts", "../compute/lab-artifact-contract.ts"],
  ["../../schemas/src/run-artifact-envelope.ts", "../compute/run-artifact-envelope.ts"],
  ["../../datasets-core/src/csv-handoff.ts", "../datasets/csv-handoff.ts"],
  ["../../visualization/src/colors.ts", "../visualization/colors.ts"],
  ["../../../frontend/src/lib/api/cloud-types", "../api/cloud-types"],
];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/workspace");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`storage-core source missing: ${file}`);
  let contents = fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n");
  for (const [from, to] of SPECIFIER_REWRITES) contents = contents.replaceAll(from, to);
  fs.writeFileSync(target, contents);
}
console.log(`storage-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
