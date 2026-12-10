const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");

const source = fs.readFileSync(path.join(__dirname, "../src/app/app/page.tsx"), "utf8");

test("Learn mode offers guided steps and a prediction answer from current held-out metrics", () => {
  assert.match(source, /Guided experiment steps/);
  assert.match(source, /learnAccuracyAnswer = family === "classification" && classMetrics && Number\.isFinite\(classMetrics\.accuracy\)/);
  assert.match(source, /held-out accuracy is \{\(learnAccuracyAnswer \* 100\)\.toFixed\(1\)\}%/);
  assert.match(source, /classMetrics\.accuracy/);
  assert.match(source, /Answer unavailable until current classification metrics finish/);
  assert.match(source, /Accuracy is the share classified correctly; it can hide poor results for a less common class/);
});
