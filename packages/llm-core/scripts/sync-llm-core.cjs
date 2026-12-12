"use strict";

/**
 * Sync llm-core sources into their two frontend homes.
 * sampling.mjs lives in frontend/src/lib/transformer (beside the fixture
 * it samples from); its two imports are rewritten per location:
 * package-relative in source, frontend-relative in the copy.
 * Same pattern as the other extracted packages; EOLs normalized.
 */

const fs = require("node:fs");
const path = require("node:path");

const LLM_FILES = [
  "tokenizer-core.mjs",
  "tokenizer-core.d.mts",
  "tokenizer-experiment.mjs",
  "sampling-controls.mjs",
  "sampling-controls.d.mts",
  "inference-efficiency.mjs",
  "inference-efficiency.d.mts",
];
const TRANSFORMER_FILES = ["sampling.mjs", "sampling.d.mts"];

const sourceDir = path.resolve(__dirname, "../src");
const llmTarget = path.resolve(__dirname, "../../../frontend/src/lib/llm");
const transformerTarget = path.resolve(__dirname, "../../../frontend/src/lib/transformer");

for (const file of LLM_FILES) {
  const source = path.join(sourceDir, file);
  if (!fs.existsSync(source)) throw new Error(`llm-core source missing: ${file}`);
  fs.writeFileSync(path.join(llmTarget, file), fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
for (const file of TRANSFORMER_FILES) {
  const source = path.join(sourceDir, file);
  if (!fs.existsSync(source)) throw new Error(`llm-core source missing: ${file}`);
  let contents = fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n");
  if (file === "sampling.mjs") {
    contents = contents
      .replace("../../transformer-core/src/tiny-transformer.ts", "./tiny-transformer.ts")
      .replace('from "./sampling-controls.mjs"', 'from "../llm/sampling-controls.mjs"');
  }
  fs.writeFileSync(path.join(transformerTarget, file), contents);
}
console.log(`llm-core synced (${LLM_FILES.length + TRANSFORMER_FILES.length} files)`);
