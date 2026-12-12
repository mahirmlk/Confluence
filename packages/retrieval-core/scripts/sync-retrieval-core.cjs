"use strict";

/**
 * Sync retrieval-core sources into the frontend lib copies.
 * Same pattern as evaluation-core / the classical-ml validator:
 * the package holds canonical sources; frontend copies are generated
 * artifacts until the pnpm-workspace migration lands.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  "core.mjs",
  "corpus.mjs",
  "embedding-core.mjs",
  "embedding-core.d.mts",
  "ingestion-core.mjs",
  "ingestion-core.d.mts",
  "experiment.mjs",
  "rerank-answer.mjs",
  "rerank-answer.d.mts",
];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/retrieval");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`retrieval-core source missing: ${file}`);
  // Normalize EOLs so git autocrlf checkouts cannot drift the parity hashes.
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`retrieval-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
