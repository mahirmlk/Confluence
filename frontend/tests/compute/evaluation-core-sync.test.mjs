import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const here = path.dirname(fileURLToPath(import.meta.url));
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("frontend evaluation-suite copy matches the evaluation-core package source", () => {
  const source = fs.readFileSync(path.resolve(here, "../../../packages/evaluation-core/src/evaluation-suite.ts"));
  const copy = fs.readFileSync(path.resolve(here, "../../src/lib/compute/evaluation-suite.ts"));
  assert.equal(hash(copy), hash(source), "run: node packages/evaluation-core/scripts/sync-evaluation-core.cjs");
});

test("frontend lifecycle hooks run the evaluation-core sync", () => {
  const pkg = JSON.parse(fs.readFileSync(path.resolve(here, "../../package.json"), "utf8"));
  for (const hook of ["predev", "prebuild", "prestart"]) {
    assert.match(pkg.scripts[hook], /sync-evaluation-core\.cjs/u, `${hook} should sync evaluation-core`);
    assert.match(pkg.scripts[hook], /sync-classical-ml-workspace-validator\.cjs/u, `${hook} should keep validator sync`);
  }
});
