"use strict";

/**
 * Sync ui-core sources into the frontend lib copies.
 * Same pattern as the other extracted packages; EOLs normalized.
 * store.ts syncs to frontend/src/lib/store/index.ts (the frontend
 * directory-module convention); useIsMobile.ts syncs to
 * frontend/src/lib/hooks/useIsMobile.ts. Runtime imports
 * (zustand, react) are unchanged in both locations and resolve
 * from the frontend app until the pnpm workspace migration.
 */

const fs = require("node:fs");
const path = require("node:path");

const FILES = [
  { source: "store.ts", target: "store/index.ts" },
  { source: "useIsMobile.ts", target: "hooks/useIsMobile.ts" },
];

const sourceDir = path.resolve(__dirname, "../src");
const targetRoot = path.resolve(__dirname, "../../../frontend/src/lib");

for (const { source, target } of FILES) {
  const sourcePath = path.join(sourceDir, source);
  const targetPath = path.join(targetRoot, target);
  if (!fs.existsSync(sourcePath)) throw new Error(`ui-core source missing: ${source}`);
  fs.mkdirSync(path.dirname(targetPath), { recursive: true });
  fs.writeFileSync(targetPath, fs.readFileSync(sourcePath, "utf8").replace(/\r\n/gu, "\n"));
}
console.log(`ui-core synced (${FILES.length} files) -> ${path.relative(process.cwd(), targetRoot)}`);
