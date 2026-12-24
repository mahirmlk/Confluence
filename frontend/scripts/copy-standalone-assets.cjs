"use strict";
/**
 * Next.js standalone output does not include public/ or .next/static;
 * the standalone server returns 404 for them unless they are copied
 * alongside it (see Next.js standalone documentation). The local
 * compute worker lives in public/, so a missing copy surfaces as
 * "The local scientific package could not be loaded" at runtime.
 * Copy both trees when a standalone build exists; otherwise no-op.
 */
const fs = require("node:fs");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const standalone = path.join(root, ".next", "standalone");

if (!fs.existsSync(standalone)) {
  process.exit(0);
}

function copyTree(from, to) {
  if (!fs.existsSync(from)) return;
  fs.mkdirSync(path.dirname(to), { recursive: true });
  fs.cpSync(from, to, { recursive: true, force: true });
}

copyTree(path.join(root, "public"), path.join(standalone, "public"));
copyTree(path.join(root, ".next", "static"), path.join(standalone, ".next", "static"));
