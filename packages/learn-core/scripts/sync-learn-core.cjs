"use strict";

/**
 * Sync learn-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * challenges.mjs stays frontend-side for now (it depends on the
 * retrieval corpus/core — moves when that coupling is extracted).
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  "sigmoid-lesson.mjs",
  "sigmoid-lesson.d.mts",
  "learning-paths.mjs",
  "learning-paths.d.mts",
];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/learn");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`learn-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`learn-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
