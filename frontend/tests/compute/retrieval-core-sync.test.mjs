import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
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

test("frontend retrieval copies match the retrieval-core package sources", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.resolve(here, "../../../packages/retrieval-core/src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/retrieval", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("frontend lifecycle hooks run both syncs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
    assert.match(pkg.scripts[hook], /sync-retrieval-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-evaluation-core\.cjs/u, hook);
    assert.match(pkg.scripts[hook], /sync-classical-ml-workspace-validator\.cjs/u, hook);
  }
});
