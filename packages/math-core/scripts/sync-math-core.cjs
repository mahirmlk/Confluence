"use strict";

/**
 * Sync math-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * The file set is derived from src/ contents so new foundation
 * kernels join the package by being added there.
 */

const fs = require("node:fs");
const path = require("node:path");

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/math");

const files = fs.readdirSync(sourceDir).sort();
if (files.length === 0) throw new Error("math-core source directory is empty.");
for (const file of files) {
  const source = path.join(sourceDir, file);
  if (!fs.statSync(source).isFile()) continue;
  fs.writeFileSync(path.join(targetDir, file), fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`math-core synced (${files.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
