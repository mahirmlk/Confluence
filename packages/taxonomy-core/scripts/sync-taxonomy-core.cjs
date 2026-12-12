"use strict";

/**
 * Sync taxonomy-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Algorithm card UI/filtering stays frontend-side; this package
 * owns the shared boundary-family taxonomy data + tag type.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [{ source: "index.ts", target: "index.ts" }];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/taxonomy");

for (const { source, target } of FILES) {
  const sourcePath = path.join(sourceDir, source);
  if (!fs.existsSync(sourcePath)) throw new Error(`taxonomy-core source missing: ${source}`);
  fs.writeFileSync(path.join(targetDir, target), fs.readFileSync(sourcePath, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`taxonomy-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
