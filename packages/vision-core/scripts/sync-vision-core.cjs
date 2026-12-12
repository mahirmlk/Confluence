"use strict";

/**
 * Sync vision-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * The TF.js CNN/segmentation engines stay frontend-side (worker
 * transport), as does image-diffusion-core in the generative lab
 * (it consumes vit-core's fixture generator — now resolvable
 * package-internally when it moves in a follow-up extraction).
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  "image-ops.ts",
  "detection-core.mjs",
  "detection-core.d.mts",
  "vit-core.mjs",
  "vit-core.d.mts",
  "multimodal-core.mjs",
  "multimodal-core.d.mts",
];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/vision");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`vision-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`vision-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
