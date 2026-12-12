"use strict";

/**
 * Sync seo-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * The type-only `next` import is identical in both locations
 * (erased at runtime). json-ld.tsx (React structured-data
 * component) stays frontend-side as render layer.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["config.ts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/seo");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`seo-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`seo-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
