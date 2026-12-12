"use strict";

/**
 * Sync embeddings-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * The embedding explorer UI stays frontend-side; this package owns
 * the authored vectors and similarity math behind it. A pretrained
 * embedding path (tracked LLM work) would sit behind these same
 * interfaces.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["authored-embeddings.mjs", "authored-embeddings.d.mts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/embeddings");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`embeddings-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`embeddings-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
