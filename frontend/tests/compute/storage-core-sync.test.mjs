import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
const FILES = [
  "guest-runs.ts",
  "guest-run-svg.ts",
  "grounded-copilot.mjs",
  "grounded-copilot.d.mts",
  "cloud-sync.ts",
  "storage-errors.ts",
];
const SPECIFIER_PAIRS = [
  ["../../compute-core/src/local-classifier-capabilities.ts", "../compute/local-classifier-capabilities.ts"],
  ["../../compute-core/src/local-dataset-capabilities.ts", "../compute/local-dataset-capabilities.ts"],
  ["../../compute-core/src/lab-artifact-contract.ts", "../compute/lab-artifact-contract.ts"],
  ["../../schemas/src/run-artifact-envelope.ts", "../compute/run-artifact-envelope.ts"],
  ["../../datasets-core/src/csv-handoff.ts", "../datasets/csv-handoff.ts"],
  ["../../visualization/src/colors.ts", "../visualization/colors.ts"],
  ["../../../frontend/src/lib/api/cloud-types", "../api/cloud-types"],
];
const normalize = (text) => SPECIFIER_PAIRS.reduce(
  (acc, [pkg, front], index) => acc.replaceAll(pkg, `SPEC${index}`).replaceAll(front, `SPEC${index}`),
  text.replace(/\r\n/gu, "\n"),
);
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("frontend workspace copies match the storage-core package sources", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.resolve(here, "../../../packages/storage-core/src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/workspace", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("frontend lifecycle hooks run all twenty-three syncs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
    assert.match(pkg.scripts[hook], /sync-storage-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-datasets-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-taxonomy-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-privacy-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-education-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-preferences-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-tools-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-embeddings-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-rl-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-research-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-visualization\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-llm-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-transformer-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-math-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-compute-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-schemas\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-learn-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-vision-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-generative-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-forecast-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-agent-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-retrieval-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-evaluation-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-classical-ml-workspace-validator\.cjs/u, hook);
  }
});
