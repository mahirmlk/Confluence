"use strict";

/**
 * Sync datasets-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * catalog-cache.ts stays frontend-side (it depends on API client
 * types — moves with the API/database package boundary).
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["csv-handoff.ts", "csv-studio.cjs", "csv-studio.d.cts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/datasets");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`datasets-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`datasets-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
