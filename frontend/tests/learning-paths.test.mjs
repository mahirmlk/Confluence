import assert from "node:assert/strict";
import fs from "node:fs";
import { createRequire } from "node:module";
import test from "node:test";
import {
  LEARNING_PATHS,
  clearPathProgress,
  emptyPathProgress,
  pathProgress,
  readPathProgress,
  togglePathStep,
  validateLearningPaths,
  validatePathProgress,
  writePathProgress,
} from "@confluence/learn-core/learning-paths";

const require = createRequire(import.meta.url);
const { LAB_MODULES } = require("../src/lib/compute/lab-registry.cjs");

test("six paths cover the spec set with unique steps over shipped routes only", () => {
  assert.equal(validateLearningPaths(), true);
  assert.deepEqual(
    LEARNING_PATHS.map((p) => p.id),
    ["ml-from-scratch", "neural-networks", "modern-llms", "rag-engineering", "agent-reliability", "model-evaluation"],
  );
  const known = new Set([
    ...LAB_MODULES.map((l) => l.href),
    "/learn", "/app", "/workspace", "/evals",
    "/research/attention", "/research/resnet", "/research/lora", "/research/dpo",
    "/labs/copilot", "/labs/retrieval/ingestion",
  ]);
  const totalSteps = LEARNING_PATHS.reduce((sum, p) => sum + p.steps.length, 0);
  assert.ok(totalSteps >= 25, `expected >=25 steps, got ${totalSteps}`);
  for (const path of LEARNING_PATHS) {
    for (const step of path.steps) {
      assert.ok(known.has(step.href), `${path.id}/${step.id} href ${step.href} must be a shipped route`);
    }
  }
});

test("progress computation: toggle, next-step, completion, persistence validation", () => {
  let progress = emptyPathProgress();
  const path = LEARNING_PATHS[0];
  let summary = pathProgress(path, progress);
  assert.equal(summary.done, 0);
  assert.equal(summary.nextStep.id, path.steps[0].id);
  progress = togglePathStep(progress, path.steps[0].id);
  progress = togglePathStep(progress, path.steps[1].id);
  summary = pathProgress(path, progress);
  assert.equal(summary.done, 2);
  assert.equal(summary.nextStep.id, path.steps[2].id);
  // Toggling back off.
  progress = togglePathStep(progress, path.steps[0].id);
  assert.equal(pathProgress(path, progress).done, 1);
  // Unknown step + corrupt records.
  assert.throws(() => togglePathStep(progress, "nope"), /Unknown learning-path step/);
  assert.equal(validatePathProgress({ version: 99, completed: {} }), null);
  assert.deepEqual(
    validatePathProgress({ version: 1, completed: { "ml-sigmoid": true, "bogus-step": true, "ml-vectors": "yes" } }),
    { version: 1, completed: { "ml-sigmoid": true } },
  );
  // Complete a whole path.
  let complete = emptyPathProgress();
  for (const step of path.steps) complete = togglePathStep(complete, step.id);
  const done = pathProgress(path, complete);
  assert.equal(done.complete, true);
  assert.equal(done.nextStep, null);
  assert.equal(done.percent, 100);
});

test("storage round-trip mirrors the sigmoid lesson pattern", () => {
  const store = new Map();
  const storage = {
    getItem: (k) => (store.has(k) ? store.get(k) : null),
    setItem: (k, v) => store.set(k, v),
    removeItem: (k) => store.delete(k),
  };
  assert.deepEqual(readPathProgress(storage), emptyPathProgress());
  const progress = togglePathStep(emptyPathProgress(), "rag-retrieval");
  assert.equal(writePathProgress(storage, progress), true);
  assert.deepEqual(readPathProgress(storage), progress);
  store.set("confluence.learn.paths.v1", "{corrupt");
  assert.deepEqual(readPathProgress(storage), emptyPathProgress());
  assert.equal(clearPathProgress(storage), true);
  assert.equal(store.has("confluence.learn.paths.v1"), false);
});

test("learn page mounts the paths section above the sigmoid lesson", () => {
  const page = fs.readFileSync(new URL("../src/app/learn/page.tsx", import.meta.url), "utf8");
  const section = fs.readFileSync(new URL("../src/app/learn/LearningPathsSection.tsx", import.meta.url), "utf8");
  assert.match(page, /LearningPathsSection/u);
  assert.match(section, /LEARNING_PATHS/u);
  assert.match(section, /togglePathStep/u);
  assert.match(section, /never gate content|Paths never gate/u);
  assert.doesNotMatch(section, /fetch\(/u);
});
