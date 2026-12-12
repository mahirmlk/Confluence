import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["sigmoid-lesson.mjs", "sigmoid-lesson.d.mts", "learning-paths.mjs", "learning-paths.d.mts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/learn", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/learn-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./sigmoid-lesson"], "./src/sigmoid-lesson.mjs");
  assert.equal(pkg.exports["./learning-paths"], "./src/learning-paths.mjs");
  assert.match(pkg.scripts.sync, /sync-learn-core/u);
});

test("package sources run standalone (sigmoid grading + path progress)", async () => {
  const sigmoid = await import("../src/sigmoid-lesson.mjs");
  const paths = await import("../src/learning-paths.mjs");
  assert.ok(Math.abs(sigmoid.sigmoid(0) - 0.5) < 1e-12);
  assert.equal(sigmoid.gradeSigmoidAnswer(String(sigmoid.sigmoid(1))).correct, true);
  assert.equal(paths.validateLearningPaths(), true);
  const progress = paths.togglePathStep(paths.emptyPathProgress(), "ml-sigmoid");
  assert.equal(paths.pathProgress(paths.LEARNING_PATHS[0], progress).done, 1);
});
