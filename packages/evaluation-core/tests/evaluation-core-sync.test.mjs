import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const read = (relative) => fs.readFileSync(path.join(root, relative));

test("package source and synced frontend copy are byte-identical", () => {
  const source = read("src/evaluation-suite.ts");
  const copyPath = path.resolve(root, "../../frontend/src/lib/compute/evaluation-suite.ts");
  const copy = fs.readFileSync(copyPath);
  const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");
  assert.equal(hash(copy), hash(source));
});

test("package metadata declares the boundary and sync entry points", () => {
  const pkg = JSON.parse(read("package.json").toString("utf8"));
  assert.equal(pkg.name, "@confluence/evaluation-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["."], "./src/evaluation-suite.ts");
  assert.match(pkg.scripts.sync, /sync-evaluation-core/u);
  const readme = read("README.md").toString("utf8");
  assert.match(readme, /pnpm workspace/u);
  assert.match(readme, /generated artifact/u);
});

test("exported contract surface is the documented one", async () => {
  const mod = await import("../src/evaluation-suite.ts");
  for (const name of [
    "EVALUATION_SUITE_SCHEMA_VERSION",
    "CLASSIFICATION_EVALUATOR_VERSION",
    "createEvaluationSuite",
    "createEvaluationRun",
    "deriveEvaluationSummary",
    "compareEvaluationRuns",
    "evaluateRegressionGate",
  ]) {
    assert.ok(name in mod, `missing export ${name}`);
  }
});
