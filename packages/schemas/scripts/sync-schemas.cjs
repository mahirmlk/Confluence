"use strict";

/**
 * Sync schema sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * lab-artifact-contract.ts stays frontend-side for now (it imports
 * lab cores across domains — its extraction follows those).
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["worker-contract.ts", "run-artifact-envelope.ts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/compute");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`schemas source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`schemas synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
