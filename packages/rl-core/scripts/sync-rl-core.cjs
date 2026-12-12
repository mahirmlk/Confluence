"use strict";

/**
 * Sync rl-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * deep-rl.ts imports gridworld.ts package-internally in both
 * locations (same directory), so no specifier rewriting is needed.
 * The RL lab page/worker stay frontend-side (transport/render).
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["gridworld.ts", "deep-rl.ts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/rl");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`rl-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`rl-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
