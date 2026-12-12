"use strict";

/**
 * Sync visualization sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Chart components themselves stay frontend-side (React/SVG render
 * layer); this package owns the data contracts they consume.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  "colors.ts",
  "line-chart-contract.mjs",
  "line-chart-contract.d.mts",
  "provenance-copy.mjs",
  "provenance-copy.d.mts",
];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/visualization");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`visualization source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`visualization synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
