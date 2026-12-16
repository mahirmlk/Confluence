import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "../..");

test("CI frontend job runs the consolidated node test gate", () => {
  const workflow = fs.readFileSync(path.join(root, ".github/workflows/ci.yml"), "utf8");
  const frontendJob = workflow.slice(workflow.indexOf("frontend:"), workflow.indexOf("backend:"));
  assert.match(frontendJob, /npm run test:all/u);
  assert.match(frontendJob, /timeout-minutes: 30/u);
});

test("test:all enumerates every test:* script except itself without recursion", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "frontend/package.json"), "utf8"));
  assert.equal(pkg.scripts["test:all"], "node scripts/run-all-tests.cjs");
  const runner = fs.readFileSync(path.join(root, "frontend/scripts/run-all-tests.cjs"), "utf8");
  assert.match(runner, /startsWith\("test:"\)/u);
  assert.match(runner, /name !== "test:all"/u);
  assert.match(runner, /process\.exit\(1\)/u);
  const testScripts = Object.keys(pkg.scripts).filter((name) => name.startsWith("test:"));
  assert.ok(testScripts.length >= 100, `expected 100+ test scripts, got ${testScripts.length}`);
});
