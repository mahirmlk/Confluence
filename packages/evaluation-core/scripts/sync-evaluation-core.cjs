"use strict";

/**
 * Sync the evaluation-core source of truth into the frontend lib copy.
 * Same pattern as the classical-ml validator sync: the package holds the
 * canonical source; the frontend copy is a generated artifact. Until the
 * deliberate pnpm-workspace migration lands (see README), imports keep
 * resolving through the synced frontend path.
 */

const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const source = path.resolve(__dirname, "../src/evaluation-suite.ts");
const artifact = path.resolve(__dirname, "../../../frontend/src/lib/compute/evaluation-suite.ts");

const sourceContents = fs.readFileSync(source, "utf8").replace(/\r\n/gu, "\n");
const hash = crypto.createHash("sha256").update(sourceContents).digest("hex");
fs.writeFileSync(artifact, sourceContents);
console.log(`evaluation-core synced sha256=${hash} -> ${path.relative(process.cwd(), artifact)}`);
