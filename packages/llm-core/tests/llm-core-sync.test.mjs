import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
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

test("every synced file matches its frontend home (EOL + specifier normalized)", () => {
  for (const file of LLM_FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/llm", file));
    assert.equal(hash(copy), hash(source), file);
  }
  for (const file of TRANSFORMER_FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/transformer", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/llm-core");
  assert.equal(pkg.private, true);
  for (const sub of ["tokenizer-core", "tokenizer-experiment", "sampling-controls", "inference-efficiency", "sampling"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-llm-core/u);
});

test("package sources run standalone (BPE learn + seeded sampling)", async () => {
  const tokenizer = await import("../src/tokenizer-core.mjs");
  const model = tokenizer.learnBpe(tokenizer.TOKENIZER_CORPUS, 4);
  const tokens = tokenizer.tokenize("the cat", model);
  assert.ok(tokens.length >= 1 && tokens.every((t) => typeof t.text === "string" || typeof t === "string" || t.id !== undefined));
  const sampling = await import("../src/sampling.mjs");
  const outcome = sampling.runSamplingExperiment("the cat", { mode: "greedy", seed: 42, maxNewTokens: 3 });
  assert.equal(outcome.generatedTokens, 3);
  assert.equal(outcome.mode, "greedy");
  assert.match(outcome.provenance, /not pretrained/u);
});
