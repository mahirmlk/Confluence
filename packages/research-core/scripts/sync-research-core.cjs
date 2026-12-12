"use strict";

/**
 * Sync research-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Paper lab pages/workers that visualize these kernels stay
 * frontend-side; this package owns the numerical mechanisms.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  "ddpm-math.ts",
  "dpo-math.ts",
  "flash-attention-math.ts",
  "flow-matching-math.ts",
  "lora-math.ts",
  "moe-math.ts",
  "residual-gradients.ts",
];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/research");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`research-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`research-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
