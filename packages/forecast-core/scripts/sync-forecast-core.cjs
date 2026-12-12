"use strict";

/**
 * Sync forecast-core sources into the frontend lib copies.
 * Same pattern as evaluation-core / retrieval-core / agent-core:
 * the package holds canonical sources; frontend copies are generated
 * artifacts until the pnpm-workspace migration lands. EOLs normalized.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["baselines.mjs", "baselines.d.mts", "walkforward.mjs", "walkforward.d.mts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/forecast");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`forecast-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`forecast-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
