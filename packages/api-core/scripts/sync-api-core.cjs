"use strict";

/**
 * Sync api-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * Package source imports app-core config package-relatively and
 * the generated OpenAPI types type-only via the frontend path;
 * both specifiers are rewritten to their frontend forms on copy
 * (parity tests normalize them). The generated type files
 * themselves (api/types.ts, api/cloud-types.ts) stay frontend-side:
 * their openapi-typescript generators write them in place.
 * The axios runtime import is unchanged in both locations and
 * resolves from the frontend app until the workspace migration.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = ["client.ts"];

const SPECIFIER_REWRITES = [
  ["../../../frontend/src/lib/api/types", "./types"],
  ["../../app-core/src/config.ts", "@/lib/config"],
];

const sourceDir = path.resolve(__dirname, "../src");
const targetDir = path.resolve(__dirname, "../../../frontend/src/lib/api");

for (const file of FILES) {
  const source = path.join(sourceDir, file);
  const target = path.join(targetDir, file);
  if (!fs.existsSync(source)) throw new Error(`api-core source missing: ${file}`);
  let contents = fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n");
  for (const [from, to] of SPECIFIER_REWRITES) contents = contents.replaceAll(from, to);
  fs.writeFileSync(target, contents);
}
console.log(`api-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetDir)}`);
