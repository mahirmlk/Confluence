"use strict";

/**
 * Sync transformer-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * sampling.mjs stays frontend-side for now (it depends on the
 * llm sampling-controls module — moves with an llm-core extraction).
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["tiny-transformer.ts", "lora-adapter.ts", "experiment.ts", "sft-dpo-training.ts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/transformer");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`transformer-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`transformer-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
