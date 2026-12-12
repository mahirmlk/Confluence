import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
const LLM_FILES = [
  "tokenizer-core.mjs", "tokenizer-core.d.mts", "tokenizer-experiment.mjs",
  "sampling-controls.mjs", "sampling-controls.d.mts",
  "inference-efficiency.mjs", "inference-efficiency.d.mts",
];
const TRANSFORMER_FILES = ["sampling.mjs", "sampling.d.mts"];
const normalize = (text) => text
  .replace(/\r\n/gu, "\n")
  .replaceAll("../../transformer-core/src/tiny-transformer.ts", "TINY")
  .replaceAll("./tiny-transformer.ts", "TINY")
  .replaceAll("../llm/sampling-controls.mjs", "CONTROLS")
  .replaceAll("./sampling-controls.mjs", "CONTROLS");
const hash = (buf) => createHash("sha256").update(normalize(buf.toString("utf8"))).digest("hex");

test("frontend llm copies match the llm-core package sources", () => {
  for (const file of LLM_FILES) {
    const source = fs.readFileSync(path.resolve(here, "../../../packages/llm-core/src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/llm", file));
    assert.equal(hash(copy), hash(source), file);
  }
  for (const file of TRANSFORMER_FILES) {
    const source = fs.readFileSync(path.resolve(here, "../../../packages/llm-core/src", file));
    const copy = fs.readFileSync(path.resolve(here, "../../src/lib/transformer", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("frontend lifecycle hooks run all twelve syncs", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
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
