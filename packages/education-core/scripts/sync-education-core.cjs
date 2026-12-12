"use strict";

/**
 * Sync education-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Lab/learn UI that displays these explanations stays
 * frontend-side; this package owns the authored copy + lookup
 * semantics.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["learning-explanations.mjs"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/education");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`education-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`education-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
