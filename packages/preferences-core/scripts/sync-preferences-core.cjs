"use strict";

/**
 * Sync preferences-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Theme application (CSS classes/painting) stays frontend-side;
 * this package owns only preference parsing/persistence semantics.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["theme-preference.mjs", "theme-preference.d.mts"];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/preferences");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`preferences-core source missing: ${file}`);
  fs.writeFileSync(target, fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`preferences-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
