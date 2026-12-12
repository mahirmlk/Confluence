import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["tiny-transformer.ts", "lora-adapter.ts", "experiment.ts", "sft-dpo-training.ts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/transformer", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/transformer-core");
  assert.equal(pkg.private, true);
  for (const sub of ["tiny-transformer", "lora-adapter", "experiment", "sft-dpo-training"]) {
    assert.ok(pkg.exports[`./${sub}`], `missing export ./${sub}`);
  }
  assert.match(pkg.scripts.sync, /sync-transformer-core/u);
});

test("package sources run standalone (fixture forward pass sums to 1)", async () => {
  const tiny = await import("../src/tiny-transformer.ts");
  const result = tiny.runTinyTransformer("the cat sat");
  assert.ok(Math.abs(result.probabilities.reduce((s, v) => s + v, 0) - 1) < 1e-9);
  assert.equal(result.probabilities.length, tiny.outputVocabulary().length);
  const training = await import("../src/sft-dpo-training.ts");
  assert.ok(Math.abs(training.dpoLoss(
    tiny.getTinyTransformerMlpInputWeights(),
    tiny.getTinyTransformerMlpInputWeights(),
  ) - Math.LN2) < 1e-9);
});
