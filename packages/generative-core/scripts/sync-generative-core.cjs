"use strict";

/**
 * Sync generative-core sources into their two frontend homes:
 * diffusion/flow/sampler/image-diffusion cores live beside the
 * generative lab, VAE/GAN/guidance cores under frontend/src/lib/generative.
 * image-diffusion-core's vit-core import is rewritten per location
 * (package-relative in source, frontend-relative in the copy).
 * Same pattern as the other extracted packages; EOLs normalized.
 * image-diffusion-core stays frontend-side for now (it depends on the
 * vision vit-core fixture generator — cross-package dependency to be
 * resolved when vision-core is extracted).
 */

const fs = require("node:fs");
const path = require("node:path");

const LAB_FILES = [
  "diffusion-core.mjs",
  "diffusion-core.d.mts",
  "diffusion-ui.mjs",
  "diffusion-ui.d.mts",
  "flow-core.mjs",
  "flow-core.d.mts",
  "sampler-core.mjs",
  "sampler-core.d.mts",
  "image-diffusion-core.mjs",
  "image-diffusion-core.d.mts",
];
const LIB_FILES = [
  "vae-core.mjs",
  "vae-core.d.mts",
  "gan-core.mjs",
  "gan-core.d.mts",
  "guidance-core.mjs",
  "guidance-core.d.mts",
];

const sourceDir = path.resolve(__dirname, "../src");
const labTarget = path.resolve(__dirname, "../../../frontend/src/app/labs/generative");
const libTarget = path.resolve(__dirname, "../../../frontend/src/lib/generative");

for (const [files, targetDir] of [[LAB_FILES, labTarget], [LIB_FILES, libTarget]]) {
  for (const file of files) {
    const source = path.join(sourceDir, file);
    if (!fs.existsSync(source)) throw new Error(`generative-core source missing: ${file}`);
    let contents = fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n");
    // image-diffusion-core imports the vision fixture generator via the
    // @confluence/vision-core workspace specifier: rewrite it to the
    // frontend-relative specifier on copy (Phase 2 batch 2).
    if (file === "image-diffusion-core.mjs") {
      contents = contents.replace("@confluence/vision-core/vit-core", "../../../lib/vision/vit-core.mjs");
    }
    fs.writeFileSync(path.join(targetDir, file), contents);
  }
}
console.log(`generative-core synced (${LAB_FILES.length + LIB_FILES.length} files)`);
