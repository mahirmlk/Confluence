"use strict";

/**
 * Sync privacy-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Consent UI (banner/dialog) stays frontend-side; this package
 * owns consent persistence + change-event semantics only.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["analytics-consent.ts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/privacy");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`privacy-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`privacy-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
