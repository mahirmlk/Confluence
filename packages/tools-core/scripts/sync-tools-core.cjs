"use strict";

/**
 * Sync tools-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Tool UI components (code generator panel) stay frontend-side;
 * this package owns the deterministic code-generation logic.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["local-python-code.mjs", "local-python-code.d.mts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/tools");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`tools-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`tools-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
