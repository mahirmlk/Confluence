"use strict";

/**
 * Sync app-core sources into the frontend lib copies (lib root).
 * Same pattern as the other extracted packages; EOLs normalized.
 * Both modules are pure (injected storage / process.env reads at
 * load), so no specifier rewriting is needed.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["audience-mode.mjs", "audience-mode.d.mts", "config.ts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`app-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`app-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
