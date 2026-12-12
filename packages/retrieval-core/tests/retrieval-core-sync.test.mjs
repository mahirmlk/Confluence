import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = [
  "core.mjs",
  "corpus.mjs",
  "embedding-core.mjs",
  "embedding-core.d.mts",
  "ingestion-core.mjs",
  "ingestion-core.d.mts",
  "experiment.mjs",
  "rerank-answer.mjs",
  "rerank-answer.d.mts",
];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/retrieval", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/retrieval-core");
  assert.equal(pkg.private, true);
  for (const sub of ["core", "corpus", "embedding-core", "ingestion-core", "experiment", "rerank-answer"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-retrieval-core/u);
});

test("package sources are importable standalone (relative imports intact)", async () => {
  const core = await import("../src/core.mjs");
  const corpus = await import("../src/corpus.mjs");
  for (const name of ["tokenize", "chunkDocument", "buildChunkIndex", "searchBM25", "evaluateRetrieval", "assembleContext"]) {
    assert.equal(typeof core[name], "function", `core.${name}`);
  }
  assert.ok(Array.isArray(corpus.corpus) && corpus.corpus.length > 0);
  assert.ok(corpus.guidedQueries.length >= 4);
});
